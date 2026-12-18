# ML Mask: make the mask from the flat with a trained model

**Status: prototype.** The model is downloaded from a GitHub Release file, see "Model file" below.

The **ML Mask** button in the Mask tab of SkyFit (`Utils/SkyFit2.py`) makes a first draft of `mask.bmp` from the night's `flat.bmp`. It uses a trained U-Net, run with TensorFlow Lite. You then check it and fix it with the polygon and brush tools, and save it like any other mask.

## What it does

- Input: `flat.bmp` from the data folder (a grayscale flat, normally 1280x720).
- Output: an object mask in the usual RMS convention, **0 (black) = object, masked; 255 (white) = sky**.
- The mask is loaded into the editor as polygons (plus a brush layer for fine details), so everything stays editable.
- It **replaces the current mask** in the editor. Use *Load* to bring the old one back.
- A camera needs one mask, since the camera does not move. Make it once and keep using it.

**Always check the result.** On cameras the model has never seen it misses some of the object, mostly small objects (under 5% of the picture) and objects in a corner of a very dark flat. On 79 new cameras it found about 82% of the object. It is a starting point, not a finished mask. The numbers and the method are in the model card.

## Requirements

1. **A `flat.bmp` in the data folder.** RMS makes one at the end of each night. Without it the button shows a message.
2. **A TensorFlow Lite runtime.** RMS already installs one with `pip install -r requirements.txt` (`ai-edge-litert` on newer Python, `tflite-runtime` on older Python). Nothing extra is needed. If none is found, the button is greyed out and its tooltip says so. RMS itself is not affected.
3. **The model file** (about 4.4 MB, see below).

No PyTorch and no GPU are needed. Making a mask takes about half a second on a normal computer. (On a Raspberry Pi it has not been measured.)

## Model file

The model is **not stored in the git repository**. RMS looks for it as `share/automask/unet_v2.tflite`. If it is not there, the first time you click ML Mask:

1. RMS asks before downloading it.
2. It saves the file as `share/automask/unet_v2.tflite` and checks its SHA-256. A file that does not match is deleted.

After that, the saved file is used and nothing is downloaded again. The file name carries the model version, so a newer model gets a new name and is downloaded when needed.

**No internet, or the download does not work?** Put the file anywhere on the computer and point RMS to it:

```
export RMS_AUTOMASK_MODEL=/path/to/unet_v2.tflite
```

(`set RMS_AUTOMASK_MODEL=C:\path\unet_v2.tflite` on Windows.) This is used instead of the download.

The download link is `MODEL_URL` in `RMS/Routines/AutoMask.py`: the file `unet_v2.tflite` in the release `model-v2` of https://github.com/aman-cs-dev/gmn-sky-mask . The same repository has the training code, the model card with all results, and (as release files) the training and test pictures.

## About the model file

- A small U-Net (4.4 million weights, 5 levels, no pretrained encoder), trained on 1764 flats from GMN cameras by copying a bigger U-Net (distillation), converted from PyTorch to TFLite.
- The weights are stored as 8-bit integers (about 4 times smaller than the float file); the calculations run in float. On 4 test sets this changed the masks in under 0.015% of the pixels and the IoU by 0.0003 or less compared with the PyTorch model.
- Input: two channels at 512x288, float32: (1) the brightness relative to the picture, and (2) a **black top-hat**: how much darker a dot is than the closing of the picture with a 121x121 square window (large at dark objects in a brighter area). Both are made in `inputChannels()` with numpy and cv2. Output: probabilities.
- File size: 4.4 MB (4,441,904 bytes). SHA-256: `1de086cc677fac65286aa4768415feab2de2e71173f4fff0ad21306fb4c91c60`.
- Version 1 of the model (ResNet34 U-Net, 24.7 MB, other input channels) was used in the first prototype; it is a little more accurate on new cameras (pooled IoU 0.744 against 0.701 on 79 new cameras) and about equal on known cameras (0.807 against 0.799). **Do not use the version 1 file with this code**: it expects different input channels, has the same input shape, and would give wrong masks without an error.

## Messages you may see

| Message | What to do |
|---|---|
| No flat.bmp was found in the data folder | Open a night folder that contains `flat.bmp`. |
| ML Mask needs a TensorFlow Lite runtime | Run `pip install -r requirements.txt`. |
| The ML Mask model is not available for download yet | Use `RMS_AUTOMASK_MODEL` with a local file. |
| The model could not be downloaded | Check the internet connection, or use `RMS_AUTOMASK_MODEL`. |
| The downloaded model file is damaged ... checksum | The file was deleted; try again. |
| The model file could not be loaded | The file is damaged, or the TFLite runtime is too old for it. |
| The flat has a different size than the image | The flat and the images of the folder must have the same resolution. |

## Settings in the code

In `RMS/Routines/AutoMask.py`:

- `CUTOFF = 0.10`: a pixel is object when the model's probability is at least this. A lower value paints more (safer: leaving a tree unmasked is worse than masking a little extra sky).
- `MODEL_VERSION`, `MODEL_FILE`, `MODEL_URL`, `MODEL_SHA256`: the model that is downloaded.
- Environment variables: `RMS_AUTOMASK_MODEL` (use this file), `RMS_AUTOMASK_URL` (use this link, for tests).

## Limits

- Tested on whole-night flats at 1280x720 (a few at 1920x1080), not on single video frames or FF `avepixel` images.
- Weakest on small objects (under 5% of the picture), on objects in a corner of a very dark or noisy flat, and on new cameras.
- Pictures that are not 16:9 are stretched to the model's input size.

Model card, training code and data: https://github.com/aman-cs-dev/gmn-sky-mask (code and models: GPL-3.0). The training and test pictures are flats and masks of GMN cameras; they are released with that repository.
