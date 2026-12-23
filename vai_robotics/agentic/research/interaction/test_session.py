import unittest

from .session import image_block, text_block, trim_images


class ToolObservationReplay(unittest.TestCase):
    def message(self, n):
        return {"role": "tool", "content": [text_block(f"images/{n}.png view"), image_block(b"abc", "png")]}

    def test_old_tool_images_become_reopenable_references(self):
        messages = [self.message(n) for n in range(5)]
        self.assertEqual(trim_images(messages, max_images=4), 2)
        for n, m in enumerate(messages):
            block = m["content"][-1]
            if n < 2:
                self.assertIn(f"images/{n}.png", block["text"])
            else:
                self.assertEqual(block["type"], "image_url")
        self.assertEqual(trim_images(messages, max_images=4), 0)

    def test_encoded_byte_budget_and_user_content(self):
        messages = [dict(self.message(0), role="user"), self.message(1), self.message(2)]
        self.assertEqual(trim_images(messages, max_encoded=7), 1)
        self.assertEqual(messages[0]["content"][-1]["type"], "image_url")
        self.assertEqual(messages[-1]["content"][-1]["type"], "image_url")
