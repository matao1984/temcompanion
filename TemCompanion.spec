# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all, collect_submodules

datas=[('src/TemCompanion/colormap.pkl', 'TemCompanion'),
        ('src/TemCompanion/icons/*.png', 'TemCompanion/icons'),
        ('src/TemCompanion/icons/icon.ico', 'TemCompanion/icons'),
	('src/TemCompanion/default_config.json', 'TemCompanion'),
    ('src/TemCompanion/docs/*.md', 'TemCompanion/docs'),
    ('src/TemCompanion/docs/js/mathjax.js', 'TemCompanion/docs/js'),
    ('src/TemCompanion/docs/js/mathjax', 'TemCompanion/docs/js/mathjax')
    ]

binaries = []

pathex = ['src']
hiddenimports = ['imagecodecs._shared', 'imagecodecs._imcd', 'pymdownx.arithmatex']
hiddenimports += collect_submodules('markdown.extensions')
tmp_ret = collect_all('dateutil')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('rsciio')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['src/launcher.py'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='TemCompanion',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['src/TemCompanion/TemCompanion-icon.png'],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='TemCompanion',
)
app = BUNDLE(
    coll,
    name='TemCompanion.app',
    icon='src/TemCompanion/icons/icon.png',
    bundle_identifier=None,
)
