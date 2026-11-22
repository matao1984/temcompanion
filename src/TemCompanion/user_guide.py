"""Offline Markdown and MathJax rendering for the in-app User Guide."""

from pathlib import Path
import sys

import markdown
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWebEngineWidgets import QWebEnginePage, QWebEngineSettings, QWebEngineView
from PyQt5.QtWidgets import QMessageBox


def render_user_guide(guide_dir):
    guide_dir = Path(guide_dir)
    for asset in (
        "js/mathjax.js",
        "js/mathjax/tex-svg.js",
        "js/mathjax/input/tex/extensions/physics.js",
    ):
        if not (guide_dir / asset).is_file():
            raise FileNotFoundError(f"Missing User Guide asset: {guide_dir / asset}")
    text = (guide_dir / "User Guide.md").read_text(encoding="utf-8")
    html = markdown.markdown(
        text,
        extensions=["extra", "codehilite", "tables", "toc", "pymdownx.arithmatex"],
        extension_configs={"pymdownx.arithmatex": {"generic": True}},
    )
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
    body {{ font-family: Arial, sans-serif; line-height: 1.6; padding: 20px; }}
    h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
    h2 {{ color: #34495e; margin-top: 30px; }}
    h3 {{ color: #7f8c8d; }}
    code {{ background-color: #f4f4f4; padding: 2px 6px; border-radius: 3px; }}
    pre {{ background-color: #f4f4f4; padding: 10px; border-radius: 5px; overflow-x: auto; }}
    a {{ color: #3498db; }}
    ul {{ margin-left: 20px; }}
    li {{ margin: 5px 0; }}
</style>
<script src="js/mathjax.js"></script>
<script src="js/mathjax/tex-svg.js"></script>
</head>
<body>
{html}
</body>
</html>"""


class UserGuidePage(QWebEnginePage):
    def javaScriptConsoleMessage(self, level, message, line_number, source_id):
        if level == QWebEnginePage.ErrorMessageLevel:
            print(
                f"User Guide JavaScript error in {source_id}:{line_number}: {message}",
                file=sys.stderr,
            )

    def acceptNavigationRequest(self, url, navigation_type, is_main_frame):
        if navigation_type == QWebEnginePage.NavigationTypeLinkClicked:
            if url.scheme() in ("http", "https", "mailto"):
                if not QDesktopServices.openUrl(url):
                    QMessageBox.warning(
                        self.view(), "User Guide", f"Cannot open link: {url.toString()}"
                    )
                return False
        return super().acceptNavigationRequest(url, navigation_type, is_main_frame)


class UserGuideView(QWebEngineView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setPage(UserGuidePage(self))
        self.settings().setAttribute(
            QWebEngineSettings.LocalContentCanAccessRemoteUrls, False
        )
