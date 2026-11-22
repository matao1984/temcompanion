window.MathJax = {
  loader: { load: ["[tex]/physics"] },
  tex: {
    packages: { "[+]": ["physics"] },
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex",
  },
};
