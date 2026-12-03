import pytest
import SimpleITK as sitk
from pathlib import Path
from itertools import product, chain

# MRC does not support all pixel types, and DICOM is only used for 2D images.
_params_3d = list(
    chain(
        product(
            [
                sitk.sitkInt8,
                sitk.sitkUInt8,
                sitk.sitkInt16,
                sitk.sitkUInt16,
                sitk.sitkFloat32,
            ],
            ["nrrd", "nii", "mha"],
        ),
        product(
            [sitk.sitkUInt8, sitk.sitkInt16, sitk.sitkUInt16, sitk.sitkFloat32],
            ["mrc"],
        ),
    )
)

_params_2d = list(
    chain(
        product(
            [
                sitk.sitkInt8,
                sitk.sitkUInt8,
                sitk.sitkInt16,
                sitk.sitkUInt16,
                sitk.sitkFloat32,
            ],
            ["nrrd", "nii", "mha"],
        ),
        product(
            [
                sitk.sitkInt8,
                sitk.sitkUInt8,
                sitk.sitkInt16,
                sitk.sitkUInt16,
                sitk.sitkInt32,
                sitk.sitkUInt32,
            ],
            ["dcm"],
        ),
    )
)


def to_ids(p):
    pixel_type, extension = p
    return f"{extension}_{sitk.GetPixelIDValueAsString(pixel_type).replace(' ', '_')}"


def _write_image(tmp_path_factory, size, param, prefix) -> Path:
    pixel_type, extension = param
    name = sitk.GetPixelIDValueAsString(pixel_type).replace(" ", "_")
    fn = Path(tmp_path_factory.mktemp("data")) / f"{prefix}_{name}.{extension}"
    sitk.WriteImage(sitk.Image(size, pixel_type), fn)
    return fn


@pytest.fixture(scope="session", params=_params_3d, ids=to_ids)
def image_fixture(request, tmp_path_factory) -> Path:
    return _write_image(tmp_path_factory, [256, 128, 64], request.param, "image")


@pytest.fixture(scope="session", params=_params_2d, ids=to_ids)
def image_fixture_2d(request, tmp_path_factory) -> Path:
    return _write_image(tmp_path_factory, [512, 256], request.param, "image_2d")
