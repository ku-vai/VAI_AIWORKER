// Loaded once with the Viser scene. All times here are in milliseconds.
function startTeleopScene(config) {
    window.ur5eMotion?.dispose();
    const bufferMs = 35;
    const gapMs = 150;
    const samples = [];
    let frameId;
    let lastArrival;
    let clockOffset;
    let lastDrawn;

    // Each packet is [server time, continuous segment, J1..J6 (rad), RG2 gap (mm)].
    function receive(sample) {
        if (sample === null) {
            samples.length = 0;
            return;
        }
        const now = performance.now();
        const previous = samples.at(-1);
        if (!previous || sample[1] !== previous[1] || sample[0] - previous[0] > gapMs ||
            now - lastArrival > gapMs || sample[0] <= previous[0]) {
            samples.length = 0;
            clockOffset = now - sample[0];
        } else {
            // Track the least delayed arrival, allowing slow drift between clocks.
            clockOffset = Math.min(clockOffset + (now - lastArrival) * 0.001, now - sample[0]);
        }
        lastArrival = now;
        samples.push(sample);
        if (samples.length > 10) samples.shift();
    }

    // Viser reads nodePoseData before rendering, including after a mesh remount.
    function rotate(poses, path, w, x, y, z) {
        const pose = poses[path];
        pose.wxyz = [w, x, y, z];
        if (pose.poseUpdateState !== "waitForMakeObject") pose.poseUpdateState = "needsUpdate";
    }

    function apply(poses, a, b, fraction) {
        const value = (i) => a[i] + fraction * (b[i] - a[i]);
        config.joints.forEach(([path, axis], i) => {
            const half = value(2 + i) / 2;
            const s = Math.sin(half);
            rotate(poses, path, Math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s);
        });

        // Same linkage as set_rg2_width(): the pads counter-rotate as the aperture changes.
        const projection = (value(8) / 2 + config.padInset) / config.linkLength;
        const half = Math.max(config.openStop, Math.acos(Math.min(1, projection)) - config.linkOffset) / 2;
        const c = Math.cos(half);
        const s = Math.sin(half);
        const fingers = config.fingers;
        rotate(poses, fingers.left_outer, c, -s, 0, 0);
        rotate(poses, fingers.left_inner, c, -s, 0, 0);
        rotate(poses, fingers.right_outer, 0, 0, -s, c);
        rotate(poses, fingers.right_inner, 0, 0, -s, c);
        rotate(poses, fingers.left_finger, c, s, 0, 0);
        rotate(poses, fingers.right_finger, c, s, 0, 0);
    }

    function draw(now) {
        frameId = requestAnimationFrame(draw);
        const viewer = window.__viserMutable;
        const root = viewer?.nodeRefFromName["/ur5e"];
        if (!root) return;
        if (now - lastArrival >= config.staleMs) samples.length = 0;
        // Viser owns visibility. Hide locally as well if the connection itself stalls.
        root.scale.setScalar(samples.length ? 1 : 0);
        if (!samples.length) return;

        const time = now - clockOffset - bufferMs;
        while (samples.length > 1 && samples[1][0] <= time) samples.shift();
        const a = samples[0];
        const b = samples[1] ?? a;
        if (a === b && lastDrawn === a) return;
        // Hold at the last known sample. Never predict beyond incoming feedback.
        const fraction = a === b ? 0 : Math.max(0, (time - a[0]) / (b[0] - a[0]));
        apply(viewer.nodePoseData, a, b, fraction);
        lastDrawn = a;
    }

    window.ur5eMotion = {receive, dispose: () => cancelAnimationFrame(frameId)};
    frameId = requestAnimationFrame(draw);
}
