# Drawing the mask with Auto Mask

The mask (`mask.bmp`) covers trees, buildings and everything else which hides the sky. It keeps false stars and
detections away and is needed for a correct meteor flux, so every camera with an object in view should have one.

The **Auto Mask** button in the *Mask* tab of SkyFit2 makes a draft of the mask from the flat of a night. You only have
to check and correct it. The blue info button next to it shows a short version of this guide in SkyFit2.

![The Mask tab of SkyFit2 after a click on Auto Mask](media/automask_skyfit.jpg)

## How to use it

1. Open the folder of a **clear night** in SkyFit2. It has to contain `flat.bmp`, which RMS makes at the end of the
   night. Without one, `python -m Utils.MakeFlat path/to/night` makes it.
2. Open the *Mask* tab and click **Auto Mask**. The draft is shown in red on the flat. It replaces the current mask in
   the editor, and SkyFit2 asks first if that has changes which are not saved.
3. **Check the draft**, also on the image itself: untick *Use Flat as Background*.
4. **Correct it.** Drag the points of the outlines, delete a point with a right click, add one with Ctrl + click on the
   outline, or paint (left button) and erase (right button) with the brush.
5. Click *Save Mask...* and choose the folder of the station, which is the one with its `.config` file. If you did this
   on another computer, copy `mask.bmp` into that folder.

This is needed once, and again when the camera was moved or the trees have grown. A saved SkyFit2 state does not keep a
mask which was not saved.

## What to look for

The red areas are drafts of Auto Mask, the green lines are masks drawn by the operators:

![Eight good drafts, and four which need corrections](media/automask_examples.jpg)

- **Objects which are not masked** (i, j): bright trees and walls, objects in the dark parts of the image, and mostly
  thin ones such as wires.
- **Sky which is masked** (k, l): this happens on cloudy nights and on noisy flats. If it is a large part of the image,
  use the flat of another night.
- **All-sky cameras**: the network was not made for them. Parts of the black area around the image can stay unmasked.

## How well it works

It was tested in December 2026 on the newest flats of 1254 GMN cameras. None of these flats was used in the training,
and 133 of the cameras were completely new to the network. Looking at all the new cameras and at 75 of the others:

| Draft | New cameras | Known cameras |
|---|---|---|
| Good as it is, or nearly | 115 of 133 (86%) | 65 of 75 (87%) |
| Needs a correction in one place | 15 (11%) | 9 (12%) |
| Misses the main object, or masks clouds | 3 (2%) | 1 (1%) |

## Details

- A small neural network looks at how bright every part of the flat is, and at how much darker it is than its
  surroundings. It was trained on the flats and the hand-drawn masks of 1531 GMN cameras. The training code and more
  tests are in https://github.com/aman-cs-dev/gmn-sky-mask.
- The network is in `share/automask_unet_v2.tflite` and the code in `RMS/Routines/AutoMask.py`. A pixel is masked if the
  network gives it a probability of at least 10% of being an object.
- It runs on your computer in about a second, with the TensorFlow Lite runtime which is also used by the meteor
  filter. The button is disabled if no runtime is installed. No data are sent anywhere.
