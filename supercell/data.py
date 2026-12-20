"""Data acquisition and preprocessing for the Warren et al. NetCDF release."""

from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tarfile import open as open_tar
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd
from scipy.io import netcdf_file
from sklearn.preprocessing import MinMaxScaler


DATA_PATH = Path("data/Sig_RM_Sup.nc")
DATA_URL = (
    "https://ndownloader.figshare.com/files/28190832"
    "?private_link=14bc7786a821522e975d"
)
ARCHIVE_SHA256 = "90d7ef1f28bc502393b4206b6eec781b35304a7dd33a6b95b0cf655f87cd25a6"
NETCDF_SHA256 = "30302472fe7c1a9304e717ce9bf084f524741c5cab1bb4aca2e265213e4acb69"
FEATURES = (
    "sbcape", "sbcin", "sblcl", "mucape", "mucin", "mulcl",
    "mlcape", "mlcin", "mllcl", "bwd06", "srh03", "srh01",
    "tsfc", "dsfc", "rh75", "rh01", "lr03", "lr75", "pwat",
    "grw500", "srw01", "srw03", "swv01", "swv03", "srw910",
)
SIGN_SPLIT = {"srh01", "srh03", "swv01", "swv03"}


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fetch_data(destination, archive_path=None):
    """Get the documented release, copying only its verified NetCDF member."""
    if destination.exists():
        if sha256(destination) == NETCDF_SHA256:
            return
        raise ValueError(f"Existing file differs from the verified release: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp_dir:
        temp_dir = Path(temp_dir)
        if archive_path is None:
            archive_path = temp_dir / "Supercell_SOMs.tar.gz"
            with urlopen(DATA_URL, timeout=45) as response, archive_path.open("wb") as archive:
                copyfileobj(response, archive)
        if sha256(archive_path) != ARCHIVE_SHA256:
            raise ValueError("Archive checksum mismatch. Download the original Figshare release.")

        staged = temp_dir / destination.name
        with open_tar(archive_path, "r:gz") as archive:
            member = archive.getmember("archive/Sig_RM_Sup.nc")
            if not member.isfile():
                raise ValueError("Expected a regular NetCDF file in the archive.")
            with archive.extractfile(member) as source, staged.open("wb") as target:
                copyfileobj(source, target)
        if sha256(staged) != NETCDF_SHA256:
            raise ValueError("Extracted NetCDF checksum mismatch.")
        staged.replace(destination)


def read_soundings(path):
    """Read the scalar parameters and decode report codes across all hazard slots."""
    with netcdf_file(path, mmap=True, maskandscale=True) as source:
        required = {*FEATURES, "indx", "date", "hour", "haz", "sev"}
        missing = required - source.variables.keys()
        if missing:
            raise ValueError(f"Missing NetCDF variables: {', '.join(sorted(missing))}")
        variables = source.variables
        incompatible = [name for name in FEATURES if variables[name].dimensions != ("indx",)]
        if incompatible:
            raise ValueError(f"Expected one value per sounding for: {', '.join(incompatible)}")
        observations = pd.DataFrame({name: variables[name][:].astype(float) for name in FEATURES})
        observations.insert(0, "sounding_id", variables["indx"][:].astype(int))
        observations.insert(1, "date_utc", pd.to_datetime(variables["date"][:].astype(str), format="%Y%m%d"))
        observations.insert(2, "hour_utc", variables["hour"][:].astype(int))
        hazard = variables["haz"][:].astype(float)
        severity = variables["sev"][:].astype(float)
        if any(variables[name].dimensions != ("type", "indx") for name in ("haz", "sev")):
            raise ValueError("Expected hazards and severities on the (type, indx) dimensions.")

        del variables  # Release the reference to scipy's memory-mapped arrays before closing.

    if observations["sounding_id"].duplicated().any():
        raise ValueError("Sounding IDs must be unique.")
    observations = observations.replace([np.inf, -np.inf], np.nan)
    if not np.isin(hazard, (0, 1, 2, 3)).all() or np.any(~np.any(hazard != 0, axis=0)):
        raise ValueError("Unexpected hazard codes. Expected 0 (empty), 1 (tornado), 2 (hail), or 3 (wind).")
    tornado = hazard == 1
    if not np.isin(severity[tornado], np.arange(6)).all():
        raise ValueError("Tornado reports must have a rating from 0 through 5.")

    strongest = np.max(np.where(tornado, severity, -1), axis=0)
    observations["tornado_report"] = strongest >= 0
    observations["hail_report"] = np.any(hazard == 2, axis=0)
    observations["wind_report"] = np.any(hazard == 3, axis=0)
    observations["tornado_rating"] = pd.array(np.where(strongest >= 0, strongest, np.nan), dtype="Int64")
    observations["significant_tornado_report"] = strongest >= 2
    observations["report_group"] = np.select(
        [strongest >= 2, strongest >= 0],
        ["F/EF2–5 tornado report", "F/EF0–1 tornado report"],
        default="Hail/wind reports only",
    )
    return observations


# Part B: Data preprocessing
def preprocess(observations, source_features=FEATURES, *, sign_split=SIGN_SPLIT, log_features=()):
    """Build the shared nonnegative feature matrix for the exploratory benchmark."""
    encoded = {}
    audit = []
    for name in source_features:
        values = observations[name]
        median = values.median() if values.notna().any() else np.nan
        filled = values.fillna(median)
        columns = {name: filled}
        if name in sign_split:
            columns = {
                f"{name}_positive": filled.clip(lower=0),
                f"{name}_negative": (-filled).clip(lower=0),
            }
        for column, feature in columns.items():
            if name in log_features:
                if feature.lt(0).any():
                    raise ValueError(f"Log transform requires nonnegative values: {column}")
                feature = np.log1p(feature)
            retained = feature.nunique() > 1
            if retained:
                encoded[column] = feature
            audit.append(
                dict(source=name, feature=column, retained=retained,
                     missing=int(values.isna().sum()), source_median=median,
                     encoded_min=feature.min(), encoded_max=feature.max())
            )
    if not encoded:
        raise ValueError("No variable atmospheric features remain after preprocessing.")
    features = pd.DataFrame(encoded)
    scaled = MinMaxScaler(clip=True).fit_transform(features)
    return scaled, list(features.columns), pd.DataFrame(audit)
