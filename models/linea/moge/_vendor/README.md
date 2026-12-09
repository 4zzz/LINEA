# Vendored MoGe dependencies

`utils3d_moge/` is the source package from
https://github.com/EasternJournalist/utils3d-moge at revision
`62f09d58509485564e24d5d9f6aac9ee9ebc0c37`, matching the dependency pinned by
the local MoGe checkout. Its MIT license is included as `utils3d_moge/LICENSE`.
No pip installation or changes to `sys.path` are required.

The only package modification disables the generated generic dispatcher in
`utils3d_moge/__init__.py`, because it imports a globally installed package by
name. LINEA uses the explicit `.pt` and `.np` backends, which retain their
upstream implementations and package-relative imports. Rendering functions
retain upstream optional dependencies; the MoGe loss paths use PyTorch and
the existing NumPy/SciPy dependencies.

`../utils/loss_helpers.py` contains the missing mask-aware resize and segmented
alignment helpers from microsoft/MoGe revision
`74fbce054ebed49800de42d0ad0e83495065719a`. The upstream license is included as
`LICENSE-MoGe`. These helpers are separate from LINEA's customized alignment
module. The segmented alignment wrapper delegates unsupported truncation to
the explicit `NotImplementedError` in the median helper.

The downloaded utils3d source archive is
https://codeload.github.com/EasternJournalist/utils3d-moge/tar.gz/62f09d58509485564e24d5d9f6aac9ee9ebc0c37.
Its SHA-256 is `a6917f2e641b1221daf2e2df06f4605e1754defa07abf4059fc514ddbebffc68`.
