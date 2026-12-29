import os
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QEventLoop, QTimer, QUrl
from PyQt5 import sip
from PyQt5.QtWebEngineCore import QWebEngineUrlRequestInterceptor
from PyQt5.QtWebEngineWidgets import QWebEnginePage
from PyQt5.QtWidgets import QApplication

from TemCompanion import user_guide
from TemCompanion.user_guide import UserGuideView, render_user_guide


GUIDE_DIR = Path(user_guide.__file__).resolve().parent / "docs"


class OfflineRequests(QWebEngineUrlRequestInterceptor):
    def __init__(self):
        super().__init__()
        self.remote_urls = []
        self.local_urls = []

    def interceptRequest(self, info):
        url = info.requestUrl()
        if url.scheme() in ("http", "https"):
            self.remote_urls.append(url.toString())
            info.block(True)
        elif url.isLocalFile():
            self.local_urls.append(url.toLocalFile())


class UserGuideTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_missing_assets_are_reported(self):
        with self.assertRaisesRegex(FileNotFoundError, "Missing User Guide asset"):
            render_user_guide(GUIDE_DIR / "missing")

    def test_offline_math_and_navigation(self):
        browser = UserGuideView()
        interceptor = OfflineRequests()
        browser.page().profile().setUrlRequestInterceptor(interceptor)
        self.addCleanup(sip.delete, browser)
        self.addCleanup(browser.page().profile().setUrlRequestInterceptor, None)

        loop = QEventLoop()
        result = {}

        def loaded(ok):
            result["loaded"] = ok
            browser.page().runJavaScript(
                """MathJax.startup.promise.then(() => {
                    window.guideMathReady = true;
                }).catch(e => { window.guideMathError = String(e); });"""
            )

        def inspect():
            browser.page().runJavaScript(
                """({
                    ready: !!window.guideMathReady,
                    error: window.guideMathError || '',
                    equations: document.querySelectorAll('mjx-container svg').length,
                    unrendered: Array.from(document.querySelectorAll('.arithmatex'))
                        .filter(element => !element.querySelector('mjx-container svg')).length,
                    errors: document.querySelectorAll('[data-mml-node="merror"]').length,
                    reference: !!document.querySelector('#gpa-ref-1'),
                    sigmoidSteps: Array.from(document.querySelectorAll('ol')).some(list => {
                        const steps = Array.from(list.children);
                        return steps.length === 4 &&
                            steps[2].textContent.includes('Generate a radial profile') &&
                            !!steps[2].querySelector('mjx-container[display="true"] svg') &&
                            steps[3].textContent.includes('Normalize');
                    })
                })""",
                checked,
            )

        def checked(value):
            if value and (value["ready"] or value["error"]):
                result.update(value)
                loop.quit()

        browser.loadFinished.connect(loaded)
        browser.setHtml(
            render_user_guide(GUIDE_DIR),
            QUrl.fromLocalFile(str(GUIDE_DIR / "index.html")),
        )
        timer = QTimer()
        timer.timeout.connect(inspect)
        timer.start(100)
        QTimer.singleShot(20000, loop.quit)
        loop.exec_()
        timer.stop()

        self.assertTrue(result.get("loaded"), result)
        self.assertTrue(result.get("ready"), result)
        self.assertEqual(result["error"], "")
        self.assertGreater(result["equations"], 17)
        self.assertEqual(result["unrendered"], 0)
        self.assertEqual(result["errors"], 0)
        self.assertTrue(result["reference"])
        self.assertTrue(result["sigmoidSteps"])
        self.assertEqual(interceptor.remote_urls, [])
        self.assertTrue(
            any(path.endswith("/physics.js") for path in interceptor.local_urls)
        )
        self.assertEqual(
            [path for path in interceptor.local_urls if not Path(path).exists()], []
        )

        anchor_loop = QEventLoop()
        anchor_result = {}

        def clicked(_):
            def save_hash(value):
                anchor_result["hash"] = value
                anchor_loop.quit()

            browser.page().runJavaScript("window.location.hash", save_hash)

        browser.page().runJavaScript(
            """document.querySelector('a[href="#gpa-ref-1"]').click()""", clicked
        )
        QTimer.singleShot(5000, anchor_loop.quit)
        anchor_loop.exec_()
        self.assertEqual(anchor_result.get("hash"), "#gpa-ref-1")

        with patch(
            "TemCompanion.user_guide.QDesktopServices.openUrl", return_value=True
        ) as open_url:
            accepted = browser.page().acceptNavigationRequest(
                QUrl("https://example.com/"),
                QWebEnginePage.NavigationTypeLinkClicked,
                True,
            )
            self.assertFalse(accepted)
            open_url.assert_called_once()


if __name__ == "__main__":
    unittest.main()
