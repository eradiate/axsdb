from __future__ import annotations

import errno
import glob
import json
import logging
import os
import re
import textwrap
import warnings
from collections.abc import Callable, Hashable, Mapping
from pathlib import Path
from typing import Any, Literal, NamedTuple

import attrs
import numpy as np
import pandas as pd
import pint
import xarray as xr
from cachetools import LRUCache, cachedmethod

from .error import (
    DataError,
    ErrorHandlingAction,
    ErrorHandlingConfiguration,
    ErrorHandlingPolicy,
    InterpolationError,
    get_error_handling_config,
    handle_error,
)
from .interpolation import _interp_core
from .math import lerp_indices
from .typing import PathLike
from .units import ensure_units, get_unit_registry, parse_units, xarray_to_quantity
from .util import ClosingLRUCache

logger = logging.getLogger("axsdb")


class _ThermophysicalPlan(NamedTuple):
    """
    Interpolation plan returned by :meth:`AbsorptionDatabase._thermophysical_plan`,
    invariant across calls sharing the same file, species and error handling
    policy (see that method for details).

    Used to avoid recomputing the thermophysical part of the interpolation state
    vector when iterating over the spectral dimension.
    """

    #: Species concentration coordinates present in the dataset.
    x_ds: list[Hashable]

    #: Subset of ``x_ds`` that is scalar (size 1) in the dataset.
    x_ds_scalar: list[Hashable]

    #: Subset of ``x_ds`` that is array-valued and present in the profile.
    x_ds_array: set[Hashable]

    #: Subset of ``x_ds`` that is array-valued but missing from the profile.
    x_missing: set[Hashable]

    #: (dimension, policy) pairs to bounds-check.
    bounds_checks: list[tuple[Hashable, ErrorHandlingPolicy]]

    #: Interpolation bounds mode ("fill"/"clamp"/"raise") per dimension.
    bounds: dict[Hashable, str]

    #: (lower, upper) fill values per dimension.
    fill_value: dict[Hashable, tuple[float, float]]

    #: Coordinates of the ``sigma_a`` variable.
    coords: dict[Hashable, xr.Variable]  # Reading ``.values`` on these is
    # cheaper than on the dataset's index coordinates (goes through pandas adapter
    #  on every access).

    #: (min, max) of the dataset grid for each dimension in ``bounds_checks``.
    grid_bounds: dict[Hashable, tuple[float, float]]


def _bracket_indices(
    grid: np.ndarray, query: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Find the grid points that bracket each query point, for linear
    interpolation on a monotonic (ascending or descending) grid.

    Parameters
    ----------
    grid : ndarray
        Monotonic 1-D grid.

    query : ndarray
        1-D query points.

    Returns
    -------
    i0, i1 : ndarray
        Integer indices of the bracketing grid points, such that the
        interpolated value is ``y[i0] + weight * (y[i1] - y[i0])``.

    weight : ndarray
        Interpolation weights. NaN for query points outside of the grid.
    """
    n = grid.size
    if n == 1:
        i0 = np.zeros(query.size, dtype=np.intp)
        weight = np.where(query == grid[0], 0.0, np.nan)
        return i0, i0, weight

    descending = grid[0] > grid[-1]
    left, weight = lerp_indices(grid[::-1] if descending else grid, query)
    left = left.astype(np.intp)
    if descending:
        # Map indices on the reversed grid back to the original grid
        i0 = n - 1 - left
        return i0, i0 - 1, weight
    return left, left + 1, weight


@attrs.define(slots=False, repr=False, eq=False)
class AbsorptionDatabase:
    """
    Common parent type for absorption coefficient databases.

    This class implements most of the data indexing logic common to all
    absorption coefficient databases.
    A database is composed of a set of NetCDF files compliant with the
    absorption coefficient database format specification and placed in the
    same directory. A database instance is initialized by specifying the path
    to the directory where the files are stored.

    If it exists, a ``metadata.json`` file is loaded into the :attr:`metadata`
    attribute.

    Databases are usually not initialized using the constructor, but rather
    using the class method constructors :meth:`from_directory` and
    :meth:`from_dict`.

    Parameters
    ----------
    dir_path : path-like
        Path to database root directory.

    index : DataFrame
        File index, assumed sorted by ascending wavelengths.

    spectral_coverage : DataFrame
        Dataframe that unrolls the spectral information contained in all data
        files in the database.

    metadata : dict, optional
        Dictionary that contains the database metadata.

    cache : cachetools.LRUCache, optional
        A mapping that implements an LRU caching policy.

    error_handling_config : ErrorHandlingConfiguration or dict, optional
        Default error handling policy. If unset, a global default is used.

    Notes
    -----
    A file index, stored as the :attr:`_index` private attribute, associates
    to each file the spectral region it covers. The index is preferably loaded
    from a CSV file that contains all this information; if it is not found, the
    table is built upon database initialization and saved to the database
    directory. The indexing step requires to access all files and may take a
    while. The file index table is used during queries to select efficiently the
    file where data will be read. For convenience, information about bounds
    contained in the index is assembled into a spectral mesh suitable for
    query using :func:`numpy.digitize` and stored in the :attr:`_chunks`
    dictionary.

    A spectral coverage table, stored as the :attr:`_spectral_coverage` private
    attribute, merges the spectral coordinates of all files into a consistent
    index. This table is used to provide spectral coverage information to
    higher-level components that drive the simulation. Table contents are
    preferably loaded from a CSV file; if it is not found, the table is build
    upon database initialization and saved to the database directory. This
    indexing step also requires to access all files and may take a while.

    Database access and memory usage can be controlled through two parameters:

    * File queries are stored in an LRU cache. The initial size is set to a low
      value (16) and should be appropriate for most situations. If more cache
      control is needed, the :meth:`cache_clear`,  :meth:`cache_close` and
      :meth:`cache_reset` methods can be used.
    * Datasets can be open with an eager or lazy approach. This behaviour is
      controlled using the ``lazy`` constructor parameter. In eager mode, the
      entire file used for a query is loaded into memory. This can bring
      significant access overhead when using large files. If desired, datasets
      can instead be open lazily, triggering disk access only for the specific
      data that are used.
    """

    #: Path to database root directory.
    _dir_path: Path = attrs.field(converter=lambda x: Path(x).absolute().resolve())

    @_dir_path.validator
    def _dir_path_validator(self, attribute, value):
        if not value.is_dir():
            raise ValueError(
                f"while validating '{attribute.name}': path '{value}' is not a "
                "directory"
            )

    #: File index, assumed sorted by ascending wavelengths.
    _index: pd.DataFrame = attrs.field(repr=False)

    @_index.validator
    def _index_validator(self, attribute, value):
        if value.empty:
            raise ValueError(f"while validating '{attribute.name}': index is empty")

        wavelengths = value["wl_min [nm]"].values
        if not np.all(wavelengths[:-1] < wavelengths[1:]):
            raise ValueError(
                f"while validating '{attribute.name}': index must be sorted by "
                "ascending wavelength values"
            )

    #: Dataframe that unrolls the spectral information contained in all data
    #: files in the database.
    _spectral_coverage: pd.DataFrame = attrs.field(repr=False)

    #: Dictionary that contains the database metadata.
    _metadata: dict = attrs.field(factory=dict, repr=False)

    #: Dictionary mapping spectral lookup mode keys ('wl' or 'wn') to arrays
    #: containing the nodes of the spectral chunk mesh, which is used to perform
    #: spectral coordinate-based file lookup.
    _chunks: dict[str, np.ndarray] = attrs.field(factory=dict, repr=False, init=False)

    #: File names in the index, as a numpy array (avoids pandas indexing
    #: overhead during spectral lookups).
    _filenames: np.ndarray = attrs.field(repr=False, init=False)

    #: Access mode switch: if ``True``, load data lazily; else, load data eagerly.
    lazy: bool = attrs.field(default=False, repr=False)

    #: Cache mapping a filename (as str) to the corresponding xarray Dataset.
    #: Used to avoid repeatedly opening a file when requesting data from it
    #: several times in a row. Evicted datasets are closed (see
    #: :class:`.util.ClosingLRUCache`), so this is the sole owner of open
    #: lazy file handles.
    _fname_dataset_cache: LRUCache = attrs.field(
        factory=lambda: ClosingLRUCache(16), repr=False, init=False
    )

    #: Cache mapping a resolved dataset file (by ``ds.encoding["source"]``),
    #: the species available in a thermophysical profile and an error
    #: handling configuration to the invariant part of the interpolation
    #: plan computed in :meth:`_thermophysical_plan`.
    _thermophysical_plan_cache: LRUCache = attrs.field(
        factory=lambda: LRUCache(16), repr=False, init=False
    )

    #: Cache mapping a spectral coordinate value to the filename of the
    #: dataset it resolves to, used to avoid repeated file lookups for calls
    #: that share the same spectral coordinate (e.g. sweeping CKD g-points
    #: at a fixed wavelength). Stores filenames rather than the ``Dataset``
    #: objects themselves so that :attr:`_fname_dataset_cache` remains the
    #: sole owner of open datasets.
    _wl_fname_cache: LRUCache = attrs.field(
        factory=lambda: LRUCache(16), repr=False, init=False
    )

    #: Default error handling policy. If unset, the global default is used.
    _error_handling_config: ErrorHandlingConfiguration | None = attrs.field(
        default=None,
        converter=attrs.converters.optional(ErrorHandlingConfiguration.convert),
    )

    @property
    def error_handling_config(self) -> ErrorHandlingConfiguration:
        """
        Default error handling policy. If unset, the global default is used.
        """
        return (
            self._error_handling_config
            if self._error_handling_config is not None
            else get_error_handling_config()
        )

    @error_handling_config.setter
    def error_handling_config(self, value: Any) -> None:
        try:
            self._error_handling_config = (
                None if value is None else ErrorHandlingConfiguration.convert(value)
            )
        except Exception as e:
            raise ValueError(
                "value cannot be converted to an ErrorHandlingConfiguration"
            ) from e

    def __attrs_post_init__(self):
        # Parse field names and units
        ureg = get_unit_registry()
        regex = re.compile(r"(?P<coord>.*)\_(?P<minmax>min|max) \[(?P<units>.*)\]")
        quantities = {}
        for colname in self._index.columns:
            if colname == "filename":
                continue

            m = regex.match(colname)
            units = m.group("units")
            magnitude = self._index[colname].values
            quantities[f"{m.group('coord')}_{m.group('minmax')}"] = ureg.Quantity(
                magnitude, units
            )

        # Populate spectral mesh (nodes) for both wavelength and wavenumber
        # lookup modes
        self._chunks["wl"] = np.concatenate(
            (quantities["wl_min"], [quantities["wl_max"][-1]])
        )
        self._chunks["wn"] = np.concatenate(
            (quantities["wn_max"], [quantities["wn_min"][-1]])
        )
        self._filenames = self._index["filename"].to_numpy()

    def __repr__(self) -> str:
        with pd.option_context("display.max_columns", 4):
            result = (
                f"<{type(self).__name__}> {self._dir_path}\n"
                f"Access mode: {'lazy' if self.lazy else 'eager'}\n"
                "Index:\n"
                f"{textwrap.indent(repr(self._index), '    ')}"
            )
        return result

    @staticmethod
    def _make_index(filenames: list[PathLike]) -> pd.DataFrame:
        # Implementation is concrete class-specific
        raise NotImplementedError

    @staticmethod
    def _make_spectral_coverage(filenames: list[PathLike]) -> pd.DataFrame:
        ureg = get_unit_registry()

        with xr.open_dataset(filenames[0]) as ds:
            dims = set(ds.dims)
            db_type = None
            if "w" in dims:
                db_type = "mono"
                if "g" in dims:
                    db_type = "ckd"

            if db_type is None:
                raise ValueError

            wavenumber_spectral_lookup_mode = ureg.Quantity(1.0, ds["w"].units).check(
                "[length]^-1"
            )

        index = []
        headers = ["wbound_lower [nm]", "wbound_upper [nm]"]
        rows = []

        for filename in filenames:
            filename = Path(filename)
            with xr.open_dataset(filename) as ds:
                w = xarray_to_quantity(ds["w"])

                if wavenumber_spectral_lookup_mode:  # Convert to wavelength
                    w = 1.0 / w
                w = w.m_as("nm")

                if db_type == "mono":
                    wbounds_lower = np.full((len(w),), np.nan)
                    wbounds_upper = np.full((len(w),), np.nan)
                else:
                    wbounds_lower = xarray_to_quantity(ds["wbounds"].sel(wbv="lower"))
                    wbounds_upper = xarray_to_quantity(ds["wbounds"].sel(wbv="upper"))
                    if wavenumber_spectral_lookup_mode:  # Convert to wavelength
                        wbounds_lower = 1.0 / wbounds_lower
                        wbounds_upper = 1.0 / wbounds_upper
                    wbounds_lower = wbounds_lower.m_as("nm")
                    wbounds_upper = wbounds_upper.m_as("nm")

            index.extend([(filename.name, x) for x in w])

            rows.append(np.stack((wbounds_lower, wbounds_upper), axis=1))

        index = pd.MultiIndex.from_tuples(index, names=["filename", "wavelength [nm]"])
        # Sort index by wavelength
        result = pd.DataFrame(
            np.concatenate(rows, axis=0), index=index, columns=headers
        ).sort_index(level=1)
        return result

    @classmethod
    def from_directory(
        cls,
        dir_path: PathLike,
        lazy: bool = False,
        fix: bool = True,
        error_handling_config: ErrorHandlingConfiguration | None = None,
    ) -> AbsorptionDatabase:
        """
        Initialize a CKD database from a directory that contains one or several
        datasets.

        Parameters
        ----------
        dir_path : path-like
            Path where the CKD database is located.

        lazy : bool, default: False
            Access mode switch: if True, load data lazily; else, load data
            eagerly.

        fix : bool, default: True
            If ``True``, attempt generating missing index files upon
            initialization. Otherwise, raise if they are missing.

        error_handling_config : .ErrorHandlingConfiguration or None, optional
            Default error handling policy. If unset, a global default is used.

        Returns
        -------
        AbsorptionDatabase

        Raises
        ------
        NotADirectoryError
            If ``dir_path`` does not point to an existing directory.

        FileNotFoundError
            If an index file is missing and ``fix`` is ``False``.
        """
        dir_path = Path(dir_path).resolve()

        if not dir_path.is_dir():
            raise NotADirectoryError(dir_path)

        try:
            with open(os.path.join(dir_path, "metadata.json"), encoding="utf-8") as f:
                metadata = json.load(f)
        except FileNotFoundError:
            metadata = {}

        filenames = glob.glob(os.path.join(dir_path, "*.nc"))

        def load_index(
            index_filename: PathLike,
            read_csv: Callable[[Path], pd.DataFrame],
            make_index: Callable[[list[PathLike]], pd.DataFrame],
            to_csv: Callable[[pd.DataFrame, Path], None],
        ):
            if index_filename.is_file():
                try:
                    df = read_csv(index_filename)
                except pd.errors.EmptyDataError as e:
                    raise DataError(
                        f"Error loading index file '{index_filename}'"
                    ) from e

            elif fix:
                logger.warning(
                    f"Could not find index file '{index_filename}', building it"
                )
                df = make_index(filenames)
                to_csv(df, index_filename)

            else:
                logger.critical(f"Could not find index file '{index_filename}'")
                raise FileNotFoundError(
                    errno.ENOENT, "Missing index file", index_filename
                )

            if df.empty:
                raise DataError(f"Index loaded from '{index_filename}' is empty")

            return df

        index_path = dir_path / "index.csv"
        logger.debug(f"Loading index from '{index_path}'")
        index = load_index(
            index_filename=index_path,
            read_csv=pd.read_csv,
            make_index=cls._make_index,
            to_csv=lambda df, filename: df.to_csv(filename, index=False),
        )
        index = index.sort_values(by="wl_min [nm]").reset_index(drop=True)

        spectral_coverage_path = dir_path / "spectral.csv"
        logger.debug(f"Loading spectral coverage table from '{spectral_coverage_path}'")
        spectral_coverage = load_index(
            index_filename=spectral_coverage_path,
            read_csv=lambda df: pd.read_csv(df, index_col=(0, 1)),
            make_index=cls._make_spectral_coverage,
            to_csv=lambda df, filename: df.to_csv(filename),
        )

        return cls(
            dir_path,
            index,
            spectral_coverage,
            metadata=metadata,
            lazy=lazy,
            error_handling_config=error_handling_config,
        )

    @classmethod
    def from_dict(cls, value: dict) -> AbsorptionDatabase:
        """
        Construct from a dictionary. The dictionary has a required entry ``"construct"``
        that specifies the constructor that will be used to instantiate the
        database. Additional entries are keyword arguments passed to the selected
        constructor.

        Parameters
        ----------
        value : dict
            Converted value.

        Returns
        -------
        AbsorptionDatabase
        """
        raise NotImplementedError

    @staticmethod
    def convert(value: Any, mode: Literal["mono", "ckd"]) -> AbsorptionDatabase:
        """
        Attempt conversion of a value to an absorption database.

        Parameters
        ----------
        value
            The value for which conversion is attempted.

        mode : {"mono", "ckd"}
            Mode router to the desired database type.

        Returns
        -------
        MonoAbsorptionDatabase or CKDAbsorptionDatabase

        Notes
        -----
        Conversion rules are as follows:

        * If ``value`` is a string or a path, try converting using the
          :meth:`.from_directory` constructor. The returned type is consistent
          with the active mode.
        * If ``value`` is a dict, try converting using the :meth:`.from_dict`
          constructor. The returned type is consistent with the active mode.
        * Otherwise, do not convert.
        """
        if isinstance(value, (str, Path, dict)):
            cls = get_absdb_type(mode)

            if isinstance(value, (str, Path)):
                return cls.from_directory(value)

            if isinstance(value, dict):
                return cls.from_dict(value)

        return value

    @property
    def dir_path(self) -> Path:
        """
        Database root path.
        """
        return self._dir_path

    @property
    def metadata(self) -> dict:
        """
        Database metadata.
        """
        return self._metadata

    @property
    def spectral_coverage(self) -> pd.DataFrame:
        """
        Spectral coverage table.
        """
        return self._spectral_coverage

    @cachedmethod(lambda self: self._fname_dataset_cache)
    def load_dataset(self, fname: str) -> xr.Dataset:
        """
        Convenience method to load a dataset. Results are stored in an LRU
        cache (16 datasets by default, see :meth:`cache_reset`), which limits
        the number of reload events when repeatedly querying the same file.

        The behaviour of this method is also affected by the ``lazy`` parameter:
        if ``lazy`` is ``False``, files are loaded eagerly with
        :func:`xarray.load_dataset`; if ``lazy`` is ``True``, files are loaded
        lazily with :func:`xarray.open_dataset`.

        If the ``w`` coordinate is not monotonic, then in eager mode, a warning
        is emitted and the dataset is sorted by ascending ``w``, which
        temporarily doubles its memory footprint. Regenerating the file with a
        sorted ``w`` coordinate avoids this step.

        Parameters
        ----------
        fname : str
            Name of the file that is to be loaded.

        Returns
        -------
        Dataset

        Raises
        ------
        DataError
            In lazy mode, if the ``w`` coordinate is not monotonic.
        """
        path = self._dir_path / fname

        if self.lazy:
            logger.debug("Opening '%s'" % path)  # noqa: UP031
            ds = xr.open_dataset(path)
        else:
            logger.debug("Loading '%s'" % path)  # noqa: UP031
            ds = xr.load_dataset(path)

        # Spectral lookup requires a monotonic grid
        w = ds["w"].values
        dw = np.diff(w)
        if not (np.all(dw > 0) or np.all(dw < 0)):
            if self.lazy:
                # A lazily sorted view reads one strided slice per w index:
                # multi-point queries become orders of magnitude slower
                ds.close()
                raise DataError(
                    f"The 'w' coordinate of '{path}' is not sorted, which lazy "
                    "mode does not support. Use eager mode (lazy=False) or "
                    "regenerate the file with ascending 'w'."
                )
            warnings.warn(
                f"The 'w' coordinate of '{path}' is not sorted; sorting it on "
                "load. Regenerate the file with ascending 'w' to skip this "
                "step.",
                UserWarning,
                stacklevel=2,
            )
            # isel() makes a single copy (sortby() makes two); the unsorted
            # data is freed when `ds` is rebound
            ds = ds.isel(w=np.argsort(w, kind="stable"))

        return ds

    def cache_clear(self) -> None:
        """
        Clear the cache. Cached datasets are closed in the process (see
        :class:`.util.ClosingLRUCache`).
        """
        self._fname_dataset_cache.clear()
        self._thermophysical_plan_cache.clear()
        self._wl_fname_cache.clear()

    def cache_close(self) -> None:
        """
        Close all cached datasets.
        """
        self._fname_dataset_cache.clear()
        self._wl_fname_cache.clear()

    def cache_reset(self, maxsize: int) -> None:
        """
        Reset the cache with the specified maximum size, closing any
        currently cached dataset.
        """
        self._fname_dataset_cache.clear()
        self._fname_dataset_cache = ClosingLRUCache(maxsize=maxsize)
        self._thermophysical_plan_cache = LRUCache(maxsize=maxsize)
        self._wl_fname_cache = LRUCache(maxsize=maxsize)

    def lookup_filenames(self, /, **kwargs) -> list[str]:
        """
        Look up a filename in the index table from the coordinate values passed
        as keyword arguments.

        Parameters
        ----------
        wl : quantity or array-like, optional
            Wavelength (scalar or array, quantity or unitless). If passed as a
            unitless value, it is interpreted using the units of the wavelength
            chunk bounds.

        wn : quantity or array-like, optional
            Wavenumber (scalar or array, quantity or unitless). If passed as a
            unitless value, it is interpreted using the units of the wavenumber
            chunk bounds.

        Returns
        -------
        filenames : list of str
            Names of the successfully looked up files, relative to the database
            root directory.

        Raises
        ------
        ValueError
            If the requested spectral coordinate is out of bounds.

        Notes
        -----
        Depending on the specified keyword argument (``wl`` or ``wn``), the
        lookup will be performed in wavelength or wavenumber mode. Both are
        equivalent.
        """
        if len(kwargs) != 1:
            raise ValueError(
                "only one of the 'wl' and 'wn' keyword arguments is allowed"
            )
        lookup_mode, values = next(iter(kwargs.items()))
        chunks = self._chunks[lookup_mode]

        # Make sure that 'values' has the right units, then work on magnitudes
        values = ensure_units(np.atleast_1d(values), chunks.units).m_as(chunks.units)
        bins = chunks.magnitude

        # Perform bound check
        out_bound = (values < bins.min()) | (values > bins.max())
        if np.any(out_bound):
            # TODO: handle this error better?
            raise ValueError("out-of-bound spectral coordinate value")

        indexes = np.digitize(values, bins=bins) - 1
        return self._filenames[indexes].tolist()

    def lookup_datasets(self, /, **kwargs) -> list[xr.Dataset]:
        """
        Perform a dataset lookup based on the requested spectral coordinate.
        See :meth:`lookup_filenames` for the accepted arguments.
        """
        filenames = self.lookup_filenames(**kwargs)
        return [self.load_dataset(filename) for filename in filenames]

    def _resolve_dataset(self, w: pint.Quantity) -> xr.Dataset:
        """
        Resolve the dataset covering a wavelength coordinate, memoizing on
        the (scalar or array) wavelength value to avoid repeated file lookups
        for calls that share the same spectral coordinate.
        """
        chunks = self._chunks["wl"]
        key = tuple(np.atleast_1d(w.m_as(chunks.units)).tolist())
        fname = self._wl_fname_cache.get(key)
        if fname is None:
            fname = self.lookup_filenames(wl=w)[0]
            self._wl_fname_cache[key] = fname
        return self.load_dataset(fname)

    def eval_sigma_a_mono(
        self,
        w: pint.Quantity,
        thermoprops: xr.Dataset,
        error_handling_config: ErrorHandlingConfiguration | None = None,
    ) -> xr.DataArray:
        """
        Compute the absorption coefficient given spectral coordinates and a
        thermophysical profile (mono variant). The default implementation
        raises.

        Parameters
        ----------
        w : quantity
            The wavelength for which the absorption coefficient is evaluated.

        thermoprops : Dataset
            The thermophysical profile for which the absorption coefficient is
            evaluated.

        error_handling_config : ErrorHandlingConfiguration, optional
            The error handling policy applied if coordinates are missing, do not
            have the appropriate dimension or are out of the dataset's bounds.
            If set, this overrides the configuration set in
            :data:`error_handling_config`.

        Returns
        -------
        ~xarray.DataArray
            A data array containing the evaluated absorption coefficient as a
            function of the spectral coordinate and altitude.
        """
        raise NotImplementedError

    def eval_sigma_a_ckd(
        self,
        w: pint.Quantity,
        g: float,
        thermoprops: xr.Dataset,
        error_handling_config: ErrorHandlingConfiguration | None = None,
    ) -> xr.DataArray:
        """
        Compute the absorption coefficient given spectral coordinates and a
        thermophysical profile (CKD variant). The default implementation raises.

        Parameters
        ----------
        w : quantity
            The wavelength for which the absorption coefficient is evaluated.
            Must be scalar or length-1.

        g : float
            The g-point for which the absorption coefficient is evaluated.

        thermoprops : Dataset
            The thermophysical profile for which the absorption coefficient is
            evaluated.

        error_handling_config : ErrorHandlingConfiguration, optional
            The error handling policy applied if coordinates are missing, do not
            have the appropriate dimension or are out of the dataset's bounds.
            If set, this overrides the configuration set in
            :data:`error_handling_config`.

        Returns
        -------
        ~xarray.DataArray
            A data array containing the evaluated absorption coefficient as a
            function of the spectral coordinate and altitude.
        """
        raise NotImplementedError

    def _thermophysical_plan(
        self,
        ds: xr.Dataset,
        thermoprops: xr.Dataset,
        error_handling_config: ErrorHandlingConfiguration,
    ) -> _ThermophysicalPlan:
        # This part only depends on which file was loaded (ds), which species
        # are present in thermoprops, and the error handling policy — it is
        # invariant across repeated calls sharing those three, so it is
        # memoized here to avoid rebuilding it on every single (w, g) call.
        #
        # The key is built from policy contents rather than
        # id(error_handling_config): ErrorHandlingConfiguration objects are
        # often short-lived (e.g. freshly converted from a dict on each
        # call), and CPython can reuse a just-freed object's id for an
        # unrelated new object, which would otherwise silently return a
        # stale plan for a different policy.
        #
        # attrs.astuple recurses into the nested BoundsPolicy pair, so any
        # field added to ErrorHandlingPolicy/BoundsPolicy is automatically
        # picked up here, instead of requiring this key to be hand-updated
        # in lockstep.
        def _policy_key(policy: ErrorHandlingPolicy) -> tuple:
            return attrs.astuple(policy)

        key = (
            # `ds` is always sourced from `load_dataset`, which sets
            # `encoding["source"]` via xr.open_dataset/xr.load_dataset, so
            # this id() fallback never fires on the real loading path. It
            # only guards a caller that would build/copy an in-memory
            # Dataset and call this method directly, bypassing
            # `load_dataset` — do not do that without revisiting this key.
            ds.encoding.get("source", id(ds)),
            frozenset(dv for dv in thermoprops.data_vars if dv.startswith("x_")),
            _policy_key(error_handling_config.t),
            _policy_key(error_handling_config.p),
            _policy_key(error_handling_config.x),
        )
        plan = self._thermophysical_plan_cache.get(key)
        if plan is not None:
            return plan

        # List requested species concentrations
        x_ds = [coord for coord in ds.coords if coord.startswith("x_")]
        x_ds_scalar = [coord for coord in x_ds if ds[coord].size == 1]
        x_ds_array = set(x_ds) - set(x_ds_scalar)

        x_thermoprops = [dv for dv in thermoprops.data_vars if dv.startswith("x_")]
        x_missing = set(x_ds_array) - set(x_thermoprops)
        x_ds_array = x_ds_array - x_missing

        # Check bounds for each dimension and apply the configured policy
        # (IGNORE: skip, WARN: emit warning, RAISE: raise error).
        # Now supports asymmetric policies for lower and upper bounds.
        bounds_checks = [
            ("t", error_handling_config.t),
            ("p", error_handling_config.p),
            *[(x, error_handling_config.x) for x in x_ds_array],
        ]

        # Build bounds mode and fill value dicts from error handling config
        # The interpolation layer supports:
        # - Symmetric modes: bounds="fill" or "clamp"
        # - Asymmetric fill values: fill_value=(lower, upper)
        #
        # For asymmetric modes (e.g., clamp lower, fill upper), we need to
        # handle this differently since the interpolation layer doesn't support
        # per-bound mode control. Strategy:
        # - If both bounds use "clamp": use bounds="clamp"
        # - If both bounds use "fill": use bounds="fill" with fill_value tuple
        # - If mixed: use bounds="fill" and apply clamping manually
        #   (for now, fall back to "fill" - TODO: implement mixed mode support)

        bounds = {}
        fill_value = {}

        for dim, policy in bounds_checks:
            lower_policy, upper_policy = policy.bounds  # Unpack tuple

            # Determine bounds mode
            if lower_policy.mode == upper_policy.mode:
                # Symmetric mode
                bounds[dim] = lower_policy.mode.value
            else:
                # Asymmetric mode: fall back to "fill"
                bounds[dim] = "fill"
                # TODO: Implement proper mixed clamp/fill support in interpolation layer

            # Determine fill values (None → NaN)
            lower_fill = (
                np.nan if lower_policy.fill_value is None else lower_policy.fill_value
            )
            upper_fill = (
                np.nan if upper_policy.fill_value is None else upper_policy.fill_value
            )
            fill_value[dim] = (lower_fill, upper_fill)

        coords = {
            name: xr.Variable(var.dims, var.values, var.attrs)
            for name, var in ds["sigma_a"].coords.variables.items()
        }
        grid_bounds = {
            dim: (coords[dim].values.min(), coords[dim].values.max())
            for dim, _ in bounds_checks
        }

        plan = _ThermophysicalPlan(
            x_ds=x_ds,
            x_ds_scalar=x_ds_scalar,
            x_ds_array=x_ds_array,
            x_missing=x_missing,
            bounds_checks=bounds_checks,
            bounds=bounds,
            fill_value=fill_value,
            coords=coords,
            grid_bounds=grid_bounds,
        )
        self._thermophysical_plan_cache[key] = plan
        return plan

    @staticmethod
    def _check_thermophysical_bounds(
        grid_bounds: Mapping[Hashable, tuple[float, float]],
        coords: dict[Hashable, xr.DataArray],
        bounds_checks: list[tuple[Hashable, ErrorHandlingPolicy]],
    ) -> None:
        """
        Apply each dimension's bounds-check policy against the live query
        values, raising or warning per :func:`.handle_error` as configured.

        Parameters
        ----------
        grid_bounds : mapping
            Mapping of dimension name to the (min, max) of the dataset grid
            along that dimension, as stored in :meth:`_thermophysical_plan`.

        coords : dict
            Mapping of dimension name to the query values (thermophysical
            profile coordinates) checked against ``ds``'s grid.

        bounds_checks : list of (Hashable, ErrorHandlingPolicy)
            The (dimension, policy) pairs to check, as returned by
            :meth:`_thermophysical_plan`.
        """
        for dim, policy in bounds_checks:
            lower_policy, upper_policy = policy.bounds  # Unpack tuple

            query_vals = np.atleast_1d(
                coords[dim].values if hasattr(coords[dim], "values") else coords[dim]
            )
            grid_min, grid_max = grid_bounds[dim]
            below = query_vals < grid_min
            above = query_vals > grid_max

            # Check lower bound
            if np.any(below) and lower_policy.action is not ErrorHandlingAction.IGNORE:
                handle_error(
                    InterpolationError(
                        "Out-of-bounds values detected below lower bound on dimension "
                        f"'{dim}'"
                    ),
                    lower_policy.action,
                )

            # Check upper bound
            if np.any(above) and upper_policy.action is not ErrorHandlingAction.IGNORE:
                handle_error(
                    InterpolationError(
                        "Out-of-bounds values detected above upper bound on dimension "
                        f"'{dim}'"
                    ),
                    upper_policy.action,
                )

    def _interp_thermophysical_raw(
        self,
        plan: _ThermophysicalPlan,
        data: np.ndarray,
        dims: list[Hashable],
        old_coords: Mapping[Hashable, xr.Variable | xr.DataArray],
        thermoprops: xr.Dataset,
    ) -> tuple[np.ndarray, list[Hashable], dict]:
        """
        Interpolate raw ``sigma_a`` data on the thermophysical profile.

        Takes and returns plain numpy data instead of an ``xr.DataArray``, so
        callers can defer DataArray construction until the end of a longer
        pipeline.

        Parameters
        ----------
        plan : _ThermophysicalPlan
            Interpolation plan returned by :meth:`_thermophysical_plan`.

        data : ndarray
            Data to interpolate. Never modified in place.

        dims : list of Hashable
            Dimension names of ``data``.

        old_coords : mapping
            Coordinates of ``data`` (typically ``plan.coords``, with any
            dimension already interpolated by the caller replaced).

        thermoprops : Dataset
            Thermophysical profile.

        Returns
        -------
        data : ndarray
            Interpolated data.

        dims : list of Hashable
            Dimension names of the returned data.

        out_coords : dict
            Coordinates of the returned data.
        """
        # Select on scalar coordinates and missing concentrations
        iselect = plan.x_ds_scalar + list(plan.x_missing)
        if iselect:
            assert all(d in dims for d in iselect)
            idx = tuple(0 if d in iselect else slice(None) for d in dims)
            data = data[idx]
            dims = [d for d in dims if d not in iselect]

        # Build interpolation parameters
        coords = {"t": thermoprops["t"], "p": thermoprops["p"]}

        for x in plan.x_ds_array:
            coords[x] = thermoprops[x]

        self._check_thermophysical_bounds(plan.grid_bounds, coords, plan.bounds_checks)

        # Perform interpolation
        return _interp_core(
            data,
            dims,
            old_coords,
            coords,
            bounds=plan.bounds,
            fill_value=plan.fill_value,
        )


@attrs.define(repr=False, eq=False)
class MonoAbsorptionDatabase(AbsorptionDatabase):
    """
    Absorption coefficient database (monochromatic variant).
    """

    @staticmethod
    def _make_index(filenames) -> pd.DataFrame:
        ureg = get_unit_registry()

        headers = [
            "filename",
            "wn_min [cm^-1]",
            "wn_max [cm^-1]",
            "wl_min [nm]",
            "wl_max [nm]",
        ]
        rows = []

        for filename in filenames:
            filename = Path(filename)
            with xr.open_dataset(filename) as ds:
                w_u = ureg.Quantity(1.0, ds["w"].units)

                if w_u.check("[length]^-1"):  # wavenumber mode
                    wn_min = float(ds["w"].min()) * w_u
                    wn_max = float(ds["w"].max()) * w_u
                    wl_min = 1.0 / wn_max
                    wl_max = 1.0 / wn_min
                elif w_u.check("[length]"):  # wavelength mode
                    wl_min = float(ds["w"].min()) * w_u
                    wl_max = float(ds["w"].max()) * w_u
                    wn_min = 1.0 / wl_max
                    wn_max = 1.0 / wl_min
                else:
                    raise ValueError(f"Cannot interpret units '{w_u.units}'")

                rows.append(
                    [
                        filename.name,
                        wn_min.m_as("1/cm"),
                        wn_max.m_as("1/cm"),
                        wl_min.m_as("nm"),
                        wl_max.m_as("nm"),
                    ]
                )

        return pd.DataFrame(rows, columns=headers).sort_values("wl_min [nm]")

    @classmethod
    def from_dict(cls, value: dict) -> MonoAbsorptionDatabase:
        # Inherit docstring
        value = value.copy()
        constructor = getattr(cls, value.pop("construct"))
        return constructor(**value)

    def eval_sigma_a_mono(
        self,
        w: pint.Quantity,
        thermoprops: xr.Dataset,
        error_handling_config: ErrorHandlingConfiguration | None = None,
    ) -> xr.DataArray:
        # Inherit docstring

        if error_handling_config is None:
            error_handling_config = self.error_handling_config

        # Lookup dataset
        ds = self._resolve_dataset(w)
        plan = self._thermophysical_plan(ds, thermoprops, error_handling_config)
        sigma_a = ds.variables["sigma_a"]
        w_var = plan.coords["w"]

        # Interpolate on spectral dimension
        w_u = parse_units(w_var.attrs["units"])
        # Note: Support for wavenumber spectral lookup mode is suboptimal
        w_m = np.atleast_1d(
            (1.0 / w).m_as(w_u) if w_u.check("[length]^-1") else w.m_as(w_u)
        ).astype(np.float64)
        i0, i1, weights = _bracket_indices(w_var.values, w_m)

        # Read only the range of spectral slices that bracket the query
        # points (basic indexing: in eager mode, a view of the cached array;
        # in lazy mode, all that is read from disk), then gather the
        # bracketing slices. Linear interpolation (NaN outside of the grid)
        # is then done with a single allocation.
        m = w_m.size
        w_axis = sigma_a.dims.index("w")
        i_min = min(i0.min(), i1.min())
        i_max = max(i0.max(), i1.max())
        y = sigma_a.isel(w=slice(i_min, i_max + 1)).values
        y0 = np.take(y, i0 - i_min, axis=w_axis)
        y1 = np.take(y, i1 - i_min, axis=w_axis)
        data = np.subtract(y1, y0, dtype=np.float64)
        data *= weights.reshape([m if i == w_axis else 1 for i in range(y.ndim)])
        data += y0

        # Interpolate on thermophysical dimensions
        old_coords = dict(plan.coords)
        old_coords["w"] = xr.Variable(("w",), w_m, w_var.attrs)
        data, dims, out_coords = self._interp_thermophysical_raw(
            plan, data, list(sigma_a.dims), old_coords, thermoprops
        )

        # Drop thermophysical coordinates
        for name in ("p", "t", *plan.x_ds):
            out_coords.pop(name, None)

        assert set(dims) == {"w", "z"}
        data = data.transpose(dims.index("w"), dims.index("z"))

        return xr.DataArray(
            data,
            dims=["w", "z"],
            coords=out_coords,
            name="sigma_a",
            attrs=sigma_a.attrs,
        )


@attrs.define(repr=False, eq=False)
class CKDAbsorptionDatabase(AbsorptionDatabase):
    """
    Absorption coefficient database (CKD variant).
    """

    @staticmethod
    def _make_index(filenames) -> pd.DataFrame:
        ureg = get_unit_registry()

        headers = [
            "filename",
            "wn_min [cm^-1]",
            "wn_max [cm^-1]",
            "wl_min [nm]",
            "wl_max [nm]",
        ]
        rows = []

        for filename in filenames:
            filename = Path(filename)
            with xr.open_dataset(filename) as ds:
                w_u = ureg.Quantity(1.0, ds["w"].units)

                if w_u.check("[length]^-1"):  # wavenumber mode
                    wn_min = float(ds["wbounds"].sel(wbv="lower").min()) * w_u
                    wn_max = float(ds["wbounds"].sel(wbv="upper").max()) * w_u
                    wl_min = 1.0 / wn_max
                    wl_max = 1.0 / wn_min
                elif w_u.check("[length]"):  # wavelength mode
                    wl_min = float(ds["wbounds"].sel(wbv="lower").min()) * w_u
                    wl_max = float(ds["wbounds"].sel(wbv="upper").max()) * w_u
                    wn_min = 1.0 / wl_max
                    wn_max = 1.0 / wl_min
                else:
                    raise ValueError(f"Cannot interpret units '{w_u.units}'")

                rows.append(
                    [
                        filename.name,
                        wn_min.m_as("1/cm"),
                        wn_max.m_as("1/cm"),
                        wl_min.m_as("nm"),
                        wl_max.m_as("nm"),
                    ]
                )

        return pd.DataFrame(rows, columns=headers).sort_values("wl_min [nm]")

    @classmethod
    def from_dict(cls, value: dict) -> CKDAbsorptionDatabase:
        # Inherit docstring
        value = value.copy()
        constructor = getattr(cls, value.pop("construct"))
        return constructor(**value)

    def eval_sigma_a_ckd(
        self,
        w: pint.Quantity,
        g: float,
        thermoprops: xr.Dataset,
        error_handling_config: ErrorHandlingConfiguration | None = None,
    ) -> xr.DataArray:
        # Inherit docstring

        # TODO: Implement new bounds error handling policy. This policy is as
        #  follows:
        #  * Interpolation is done for an altitude range such that the pressure
        #    is higher than the lower bound of the pressure variable in the
        #    CKD table. This is implemented at a higher level (not here).
        #  * The default bound error handling policy for the pressure and
        #    temperature variables is 'extrapolate'.
        #  * Above the cut-off altitude, the profile is filled with zeros.
        #  Cut-off detection is implemented with pressure-based masking.

        if error_handling_config is None:
            error_handling_config = self.error_handling_config

        # Lookup dataset
        ds = self._resolve_dataset(w)
        plan = self._thermophysical_plan(ds, thermoprops, error_handling_config)
        w_var = plan.coords["w"]

        # Select bin. Stays on raw numpy throughout (instead of
        # ds["sigma_a"].sel(w=w_m, method="nearest") plus two more
        # DataArray-in/DataArray-out interpolation steps below) so only one
        # xr.DataArray is constructed, at the very end of this method.
        # Only scalar/length-1 w is supported (matches all current usage).
        w_u = parse_units(w_var.attrs["units"])
        w_m = np.atleast_1d(w.m_as(w_u))
        assert w_m.size == 1, "eval_sigma_a_ckd only supports scalar/length-1 w"
        w_m = w_m[0]

        w_vals = w_var.values
        n = w_vals.size
        if n == 1:
            w_idx = 0
        else:
            # Nearest-neighbor lookup on a sorted grid, matching xarray's
            # .sel(method="nearest") tie-break (exact midpoints resolve to
            # the upper neighbor) — verified empirically against the real
            # test fixtures. Reuses the same sorted-grid binary search as
            # lerp_indices (used for linear interpolation elsewhere in the
            # package) instead of a second, independent implementation:
            # weight < 0.5 means the query is closer to the lower grid
            # point, weight >= 0.5 (including exact midpoints) means it's
            # at least as close to the upper one.
            left_idx, weight = lerp_indices(w_vals, np.array([w_m]), bounds="clamp")
            w_idx = int(left_idx[0]) + (1 if weight[0] >= 0.5 else 0)

        # Select the spectral bin and the two g-points that bracket g (or the
        # first two, if g is out of bounds). This is basic indexing: in eager
        # mode, the result is a view of the cached array (no copy); in lazy
        # mode, only this subset is read from disk. The view is safe because
        # _interp_core never modifies its input in place.
        sigma_a = ds.variables["sigma_a"]
        g_vals = plan.coords["g"].values
        g_left = int(lerp_indices(g_vals, np.array([g]))[0][0])
        g_slice = slice(g_left, g_left + 2)
        data = sigma_a.isel(w=w_idx, g=g_slice).values
        dims = [d for d in sigma_a.dims if d != "w"]

        # Interpolate along g. `g` is a small, sorted, static grid, so this
        # uses the package's fast interpolation helper instead of
        # DataArray.interp(), which pays for a generic sortby/align pass on
        # every call.
        g_coords = {"g": xr.Variable(("g",), g_vals[g_slice])}
        data, dims, _ = _interp_core(data, dims, g_coords, {"g": g})

        # Interpolate on thermophysical dimensions
        data, dims, out_coords = self._interp_thermophysical_raw(
            plan, data, dims, plan.coords, thermoprops
        )

        # Drop thermophysical coordinates, ensure spectral dimension. The
        # spectral coordinate is the matched grid point (not the raw query
        # value), like xr.DataArray.sel(method="nearest") would give.
        for name in ("p", "t", *plan.x_ds):
            out_coords.pop(name, None)
        if "w" not in dims:
            dims = ["w", *dims]
            data = data[np.newaxis, ...]
        out_coords["w"] = ("w", w_vals[w_idx : w_idx + 1], w_var.attrs)

        assert set(dims) == {"w", "z"}
        data = data.transpose(dims.index("w"), dims.index("z"))
        dims = ["w", "z"]

        return xr.DataArray(
            data,
            dims=dims,
            coords=out_coords,
            name="sigma_a",
            attrs=sigma_a.attrs,
        )


def get_absdb_type(mode: Literal["mono", "ckd"]) -> type:
    """
    Get the :class:`.AbsorptionDatabase` subtype that corresponds to the mode
    passed mode key.

    Parameters
    ----------
    mode : {"mono", "ckd"}
        Mode key.

    Returns
    -------
    type

    Raises
    ------
    ValueError
        If ``mode`` value is unsupported.
    """
    if mode == "mono":
        return MonoAbsorptionDatabase
    elif mode == "ckd":
        return CKDAbsorptionDatabase
    else:
        raise ValueError(f"unsupported mode {mode!r}")
