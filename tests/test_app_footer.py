import unittest

from streamlit.testing.v1 import AppTest


class AppFooterTests(unittest.TestCase):
    def test_developer_credit_is_rendered_after_navigation(self) -> None:
        app = AppTest.from_file("app.py").run(timeout=60)
        self.assertTrue(
            any("Developed By Mohsin Manj" in str(item.value) for item in app.markdown)
        )

        app.radio[0].set_value("About Project").run(timeout=60)
        self.assertTrue(
            any("Developed By Mohsin Manj" in str(item.value) for item in app.markdown)
        )


if __name__ == "__main__":
    unittest.main()
