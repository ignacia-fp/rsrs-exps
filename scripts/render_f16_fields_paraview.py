#!/usr/bin/env pvpython
"""Render corrected F16 XY/XZ total fields with ParaView off screen."""

from pathlib import Path
import argparse

from paraview.simple import (
    ColorBy,
    CreateView,
    Delete,
    GetColorTransferFunction,
    Hide,
    OpenDataFile,
    ResetCamera,
    SaveScreenshot,
    Show,
    WarpByScalar,
)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xy", type=Path, required=True)
    parser.add_argument("--xz", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--relief", action="store_true")
    return parser.parse_args()


def palette(name):
    lut = GetColorTransferFunction(name)
    lut.RGBPoints = [
        0.35, 0.080, 0.120, 0.300,
        0.65, 0.105, 0.390, 0.610,
        0.85, 0.330, 0.715, 0.755,
        1.00, 0.945, 0.940, 0.735,
        1.15, 0.965, 0.690, 0.320,
        1.35, 0.890, 0.300, 0.180,
        1.65, 0.570, 0.030, 0.105,
    ]
    lut.ColorSpace = "Lab"
    lut.NanColor = [0.6, 0.6, 0.6]
    return lut


def render(args, plane, source):
    view = CreateView("RenderView")
    view.ViewSize = [1200, 1200]
    view.Background = [1.0, 1.0, 1.0]
    view.UseColorPaletteForBackground = 0
    view.OrientationAxesVisibility = 0
    view.CenterAxesVisibility = 0
    view.CameraParallelProjection = 1
    view.UseLight = 1

    field = OpenDataFile(str(args.xy if plane == "xy" else args.xz))
    array = f"preconditioned_source_{source:03d}_magnitude"
    drawable = field
    if args.relief:
        drawable = WarpByScalar(Input=field)
        drawable.Scalars = ["POINTS", array]
        drawable.ScaleFactor = 0.12
        drawable.UseNormal = 1
        # Displace away from the camera so the visual relief cannot obscure
        # the physical F16 surface at the plane intersection.
        drawable.Normal = [0.0, 0.0, -1.0] if plane == "xy" else [0.0, 1.0, 0.0]

    field_display = Show(drawable, view)
    field_display.Representation = "Surface"
    ColorBy(field_display, ("POINTS", array))
    field_display.LookupTable = palette(array)
    field_display.SetScalarBarVisibility(view, False)
    field_display.InterpolateScalarsBeforeMapping = 1
    field_display.Ambient = 0.36
    field_display.Diffuse = 0.72
    field_display.Specular = 0.10 if args.relief else 0.0
    field_display.SpecularPower = 18.0

    geometry = OpenDataFile(str(args.geometry))
    geometry_display = Show(geometry, view)
    geometry_display.Representation = "Surface"
    geometry_display.ColorArrayName = [None, ""]
    geometry_display.AmbientColor = [0.34, 0.39, 0.46]
    geometry_display.DiffuseColor = [0.68, 0.73, 0.79]
    geometry_display.Ambient = 0.18
    geometry_display.Diffuse = 0.82
    geometry_display.Specular = 0.55
    geometry_display.SpecularPower = 42.0
    geometry_display.Interpolation = "Gouraud"

    ResetCamera(view)
    center = [2.438355, 0.000009, -0.9888495]
    if plane == "xy":
        view.CameraPosition = [center[0], center[1], 45.0]
        view.CameraFocalPoint = center
        view.CameraViewUp = [0.0, 1.0, 0.0]
    else:
        view.CameraPosition = [center[0], -45.0, center[2]]
        view.CameraFocalPoint = center
        view.CameraViewUp = [0.0, 0.0, 1.0]
    view.CameraParallelScale = 14.3

    suffix = "relief" if args.relief else "flat"
    destination = args.output / f"{plane}_source_{source}_{suffix}.png"
    SaveScreenshot(str(destination), view, ImageResolution=[1200, 1200], TransparentBackground=0)

    Hide(geometry, view)
    Hide(drawable, view)
    Delete(geometry)
    if drawable is not field:
        Delete(drawable)
    Delete(field)
    Delete(view)


def main():
    args = arguments()
    args.output.mkdir(parents=True, exist_ok=True)
    for plane in ("xy", "xz"):
        for source in range(1, 4):
            print(f"[paraview] rendering plane={plane} source={source} relief={args.relief}", flush=True)
            render(args, plane, source)


if __name__ == "__main__":
    main()
