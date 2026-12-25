# AxsDB — Changelog

---

## AxsDB 0.2.2 (upcoming)

* Fixed a crash of `CKDAbsorptionDatabase._make_index()` when reading a file.

## AxsDB 0.2.1 (2026-11-22)

* `AbsorptionDatabaseFactory.register()` accepts a callable for `kwargs`,
  evaluated each time `create()` is called ({ghpr}`25`).

## AxsDB 0.2.0 (2026-11-04)

* Exposed `units` module as public API ({ghpr}`17`).
* Performance improvements ({ghpr}`20`):
  * Reduced per-call overhead of `eval_sigma_a_mono()` and `eval_sigma_a_ckd()`:
    the coordinate grids of each data file are now stored with the cached
    interpolation plan instead of being read through xarray on every call.
  * `CKDAbsorptionDatabase.eval_sigma_a_ckd()` no longer copies the selected
    spectral bin on every call: only the bin and the two g-points bracketing the
    query are read. In lazy mode, it no longer loads the entire `sigma_a`
    variable into memory on the first call.
  * Sped up `MonoAbsorptionDatabase.eval_sigma_a_mono()` about 4× by
    replacing `xarray.DataArray.interp()` on the spectral dimension with
    interpolation between the two bracketing spectral slices.
* Fixed the rebuild of a missing `spectral.csv` file, which always failed with
  a `TypeError` ({ghpr}`20`).
* Fixed `MonoAbsorptionDatabase.eval_sigma_a_mono()` returning NaN when the
  `w` coordinate of a data file is not monotonic (regression in 0.2.0rc1).
  In eager mode, such files are now sorted on load, with a warning; in lazy
  mode, loading them raises a `DataError` ({ghpr}`23`).
* Python 3.9 support is dropped; Python 3.15 is officially tested and supported.

## AxsDB 0.1.2 (2026-02-18)

* Extended CI matrix to all major OSes (Linux, macOS, Windows) and Python 3.9
  through 3.14 ({ghpr}`13`).
* Fixed `UnicodeDecodeError` when reading `metadata.json` on Windows
  ({ghpr}`13`).
* Added cross-platform coverage path mapping for multi-OS coverage aggregation
  ({ghpr}`13`).
* Added developer installation documentation ({ghpr}`13`).

## AxsDB 0.1.1 (2026-02-18)

* Added a converter to the `AbsorptionDatabase._error_handling_config` attribute
  ({ghpr}`12`).
* Added an error_handling_config argument to the
  `AbsorptionDatabase.from_directory()` constructor ({ghpr}`12`).

## AxsDB 0.1.0 (2026-02-17)

* First beta release. AxsDB is now ready for public release.
