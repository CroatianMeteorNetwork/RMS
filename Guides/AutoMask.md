# Drawing the mask with the ML Mask button

The mask (`mask.bmp`) covers trees, buildings and everything else which hides the sky. It keeps false stars and
detections away and is needed for a correct meteor flux, so every camera with an object in view should have one.

The **ML Mask** button in the *Mask* tab of SkyFit2 makes a draft of the mask from the flat of a night. It uses a small
neural network which was trained on the flats of GMN cameras and is included in RMS.

## How to use it

1. Open the folder of a **clear night** in SkyFit2. It has to contain `flat.bmp`, which RMS makes at the end of the
   night.
2. Open the *Mask* tab and click **ML Mask**. After a few seconds the draft is shown on the flat. It replaces the
   current mask in the editor, and SkyFit2 asks first if that has changes which are not saved.
3. **Check the draft and correct it** with the polygons and the brush.
4. Click *Save Mask* and copy the file to the directory with the config file of the station. A saved SkyFit2 state does
   not keep a mask which was not saved.

This is needed once, and again when the camera was moved or the trees have grown.

## What to look for

- **Sky which is masked.** This happens on cloudy nights and on noisy flats. If a large part of the sky is masked, use
  the flat of another night.
- **Objects which are not masked**, mostly small ones, bright poles and wires, and objects in the dark corners.
- **All-sky cameras.** The network was not made for them. Parts of the black area around the image can stay unmasked.

## Details

- The network is in `share/automask_unet_v2.tflite` and runs with the TensorFlow Lite runtime which is also used by the
  meteor filter. The button is disabled if no runtime is installed.
- The code is in `RMS/Routines/AutoMask.py`. A pixel is masked if the network gives it a probability of at least 10% of
  being an object.
- The training code and the measured accuracy are in https://github.com/aman-cs-dev/gmn-sky-mask.
