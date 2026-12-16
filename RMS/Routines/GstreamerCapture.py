from __future__ import print_function, division, absolute_import

import os
import sys
import time
import numpy as np
import multiprocessing

from RMS.Logger import getLogger
from RMS.Misc import AtomicFlag, runWithTimeout

log = getLogger("rmslogger")

GST_IMPORTED = False
try:
    import gi
    gi.require_version('Gst', '1.0')
    from gi.repository import Gst
    GST_IMPORTED = True

except ImportError as e:
    print('Could not import gi: {}. Using OpenCV.'.format(e))

except Exception as e:
    print('Could not import Gst: {}. Using OpenCV.'.format(e))


def _getInnerStructure(structure):
    """Get the inner Gst.Structure from a StructureWrapper if needed.

    Newer versions of PyGObject (with GStreamer 1.26+) return a StructureWrapper
    from caps.get_structure() which doesn't expose methods like get_value() or
    get_fraction() directly. This helper unwraps it.
    """
    if hasattr(structure, '_StructureWrapper__structure'):
        return structure._StructureWrapper__structure
    return structure


def getStructureValue(structure, key):
    """Get value from GStreamer structure, handling both old and new PyGObject APIs.

    Compatibility fix for PyGObject 3.50+/GStreamer 1.26+.
    """
    return _getInnerStructure(structure).get_value(key)


def getStructureFraction(structure, key):
    """Get fraction from GStreamer structure, handling both old and new PyGObject APIs.

    Compatibility fix for PyGObject 3.50+/GStreamer 1.26+.
    """
    return _getInnerStructure(structure).get_fraction(key)


class GstCaptureTest(multiprocessing.Process):
    def __init__(self, device_url, gst_decoder, video_format='BGR', video_file_dir=None, 
                 segment_duration_sec=30, nframes=100):

        super(GstCaptureTest, self).__init__()

        self.exit = AtomicFlag()

        self.device_url = device_url
        self.gst_decoder = gst_decoder
        self.video_format = video_format

        self.video_file_dir = video_file_dir
        self.segment_duration_sec = segment_duration_sec

        self.nframes = nframes

    def startCapture(self):
        self.start()

    def createGSTDevice(self):

        Gst.init(None)

        # Define the source up to the point where we want to branch off
        source_to_tee = (
            "rtspsrc buffer-mode=1 protocols=tcp tcp-timeout=5000000 retry=5 "
            "location=\"{}\" ! "
            "rtph264depay ! tee name=t"
            ).format(self.device_url)

        # Branch for processing
        processing_branch = (
            "t. ! queue ! h264parse ! {} ! videoconvert ! video/x-raw,format={} ! "
            "queue leaky=downstream max-size-buffers=100 max-size-bytes=0 max-size-time=0 ! "
            "appsink max-buffers=100 drop=true sync=0 name=appsink"
            ).format(self.gst_decoder, self.video_format)
        
         # Branch for storage - if video_file_dir is not None, save the raw stream to a file
        if self.video_file_dir is not None:

            video_location = os.path.join(self.video_file_dir, "video_%05d.mkv")
            storage_branch = (
                "t. ! queue ! h264parse ! "
                "splitmuxsink location={} max-size-time={} muxer-factory=matroskamux"
                ).format(video_location, int(self.segment_duration_sec*1e9))

        # Otherwise, skip saving the raw stream to disk
        else:
            storage_branch = ""

         # Combine all parts of the pipeline
        pipeline_str = "{} {} {}".format(source_to_tee, processing_branch, storage_branch)

        self.pipeline = Gst.parse_launch(pipeline_str)

        self.pipeline.set_state(Gst.State.PLAYING)

        return self.pipeline.get_by_name("appsink")
    
    def initStream(self):
        
        print("Initializing stream...", end="")
        self.device = self.createGSTDevice()
        print("done.")

        # Attempt to get a sample and determine the frame shape
        print("Trying to get a sample...", end="")
        sample = self.device.emit("pull-sample")
        if not sample:
            raise ValueError("Could not obtain sample.")
        print("done.")

        buffer = sample.get_buffer()
        ret, map_info = buffer.map(Gst.MapFlags.READ)
        if not ret:
            raise ValueError("Could not obtain frame.")

        # Extract video information from caps
        caps = sample.get_caps()
        if not caps:
            raise ValueError("Sample caps are None.")
            
        structure = caps.get_structure(0)
        if not structure:
            raise ValueError("Could not determine frame shape.")
        
        # Extract width, height, and format, and create frame
        width = getStructureValue(structure, 'width')
        height = getStructureValue(structure, 'height')
        self.frame_shape = (height, width, 3)

        frame = np.ndarray(shape=self.frame_shape, buffer=map_info.data, dtype=np.uint8)

        # Unmap the buffer
        buffer.unmap(map_info)

        return True
    

    def deviceIsOpened(self):

        state = self.device.get_state(Gst.CLOCK_TIME_NONE).state
        if state == Gst.State.PLAYING:
            return True
        else:
            return False

    def run(self):

        while not self.initStream():
            print("Trying to initialize stream...")
            time.sleep(1)

        print("Stream initialized.")

        # Wait until the device is opened
        device_opened = False
        for i in range(20):
            time.sleep(1)
            if self.deviceIsOpened():
                device_opened = True
                break

        print("Device opened: ", device_opened)

        # Read the given number of frames
        for i in range(self.nframes):

            frame = self.pull_frame()
            if frame is not None:
                print(i)
                #print(frame)
            

    def pull_frame(self):
        sample = self.device.emit("pull-sample")
        if not sample:
            return None

        buffer = sample.get_buffer()
        ret, map_info = buffer.map(Gst.MapFlags.READ)
        if not ret:
            return None

        caps = sample.get_caps()
        structure = caps.get_structure(0)
        width = getStructureValue(structure, 'width')
        height = getStructureValue(structure, 'height')
        frame_shape = (height, width, 3)
        frame = np.ndarray(shape=frame_shape, buffer=map_info.data, dtype=np.uint8).copy()
        buffer.unmap(map_info)
        return frame

    def stop(self):
        self.exit.set()
        self.join()





class GstVideoFile():
    def __init__(self, file_path, decoder='decodebin', video_format='GRAY8', segment_writer=None, segment_duration_sec=30):
        """ Initialize the video file stream using GStreamer. 
        
        Arguments:
            file_path: [str] The path to the video file.

        Keyword Arguments:
            decoder: [str] The decoder to use. Default is 'decodebin'. Examples: 'nvh264dec', 'avdec_h264'.
            video_format: [str] The video format to use. Default is 'GRAY8'. Examples: 'BGR', 'GRAY8'.
        
        """

        self.file_path = file_path
        self.decoder = decoder
        self.video_format = video_format
        self.segment_writer = segment_writer
        self.segment_duration_sec = segment_duration_sec

        self.height = None
        self.width = None

        self.frame_shape = None

        self.current_frame = 0

        # The first frame, pulled by initStream to get the frame shape, is kept for the first read
        self.first_frame = None

        self.pipeline = None

        # Stop the pipeline if the stream can't be initialized, so the caller can read the file in another way. The
        #   wait for the stop is bounded, as it can wait forever for a stuck decoder thread
        try:
            self.initStream()

        except Exception:
            if self.pipeline is not None:
                runWithTimeout(self.pipeline.set_state, args=(Gst.State.NULL,), timeout=10)
            raise


    def createGSTDevice(self):

        # Initialize GStreamer
        Gst.init(None)

        # Unless nvdec is specified, use decodebin. The appsink doesn't drop frames and the file source waits for
        #   it, so no frame of the file is lost (a leaky queue in front of the appsink dropped frames whenever the
        #   reader was slower than the decoder). The path is quoted, as it may contain spaces
        if self.decoder == 'nvh264dec':

            if self.segment_writer is None:

                # Case 1: NVIDIA HW decode, no segment recording.
                # Demux the MKV, parse H.264 NALs, decode with nvh264dec, convert to the
                # desired raw format, and deliver frames to appsink for processing.
                pipeline_str = (
                    "filesrc location=\"{}\" ! matroskademux ! h264parse ! {} ! "
                    "videoconvert ! video/x-raw,format={} ! "
                    "appsink emit-signals=True max-buffers=100 drop=False sync=0 name=appsink"
                    "".format(self.file_path, self.decoder, self.video_format)
                )
            else:

                # Case 2: NVIDIA HW decode + segment recording.
                # After parsing the H.264 stream, a tee splits it into two branches:
                #   Branch 1: software decode (avdec_h264) → raw frames → appsink for processing.
                #   Branch 2: re-mux the still-encoded H.264 into time-segmented MKV files via 
                #             splitmuxsink (no re-encoding needed).
                pipeline_str = (
                    "filesrc location=\"{}\" ! matroskademux name=d "
                    "d.video_0 ! h264parse ! tee name=t "
                    "t. ! queue ! avdec_h264 thread-type=slice ! videoconvert ! video/x-raw,format={} ! appsink emit-signals=True max-buffers=100 drop=False sync=0 name=appsink "
                    "t. ! queue ! splitmuxsink  name=splitmuxsink0 async-finalize=true max-size-time={} muxer-factory=matroskamux"
                    "".format(self.file_path, self.video_format, int(self.segment_duration_sec*1e9))
                )

        else:

            # Case 3: Generic fallback using decodebin (auto-selects the best available decoder).
            # decodebin handles demuxing and decoding automatically, so no explicit demuxer or
            # H.264 parser is needed. Frames are converted to the desired raw format and
            # delivered to appsink.
            pipeline_str = (
                "filesrc location=\"{}\" ! decodebin name=dec ! "
                "videoconvert ! video/x-raw,format={} ! "
                "appsink emit-signals=True max-buffers=100 drop=False sync=0 name=appsink"
            "".format(self.file_path, self.video_format)
            )

        print("Gstreamer video pipeline:")
        print(pipeline_str)
        sys.stdout.flush()

        self.pipeline = Gst.parse_launch(pipeline_str)

        # Configure the decoders which decodebin adds
        self.pipeline.connect("deep-element-added", self.configureDecoder)

        if self.segment_writer is not None:
            splitmuxsink = self.pipeline.get_by_name("splitmuxsink0")
            splitmuxsink.connect("format-location", self.segment_writer.moveSegment)

         # Start playing
        self.pipeline.set_state(Gst.State.PLAYING)

        return self.pipeline.get_by_name("appsink")



    def configureDecoder(self, pipeline, sub_bin, element):
        """ Use slice threading in the libav video decoders (e.g. avdec_h264 picked by decodebin). With frame
            threading, the decoder can deadlock when it is drained at the end of the file while the appsink
            is full: the last frames are never output, and stopping the pipeline blocks forever.
        """

        factory = element.get_factory()
        if (factory is not None) and factory.get_name().startswith('avdec_') \
                and (element.find_property('thread-type') is not None):

            Gst.util_set_object_arg(element, 'thread-type', 'slice')


    def pullFirstSample(self, timeout=10.0):
        """ Pull the first sample from the appsink. Starting the decoder can take a few seconds (e.g. creating
            the CUDA context of a hardware decoder on a busy machine), so the wait is long, but it ends early
            if the pipeline reports an error or the end of the stream (e.g. a file without frames).

        Keyword arguments:
            timeout: [float] Maximum waiting time in seconds. 10 s by default.

        Return:
            [Gst.Sample] The first sample, or None if the pipeline failed or timed out.
        """

        bus = self.pipeline.get_bus()

        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:

            sample = self.device.emit("try-pull-sample", 100*Gst.MSECOND)
            if sample:
                return sample

            message = bus.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
            if message is not None:

                # A sample which arrived just before the end of the stream can still be pulled
                if message.type == Gst.MessageType.EOS:
                    return self.device.emit("try-pull-sample", 0)

                return None

        return None


    def initStream(self):
        """ Initialize the video stream. """
        
        self.device = self.createGSTDevice()

        # Get the first sample to determine the frame shape. A blocking pull would wait forever if the pipeline
        #   failed, e.g. when no decoder for the file is installed
        sample = self.pullFirstSample()

        # If no sample was obtained, check if we can fall back to decodebin
        if not sample:

            # If a non-decodebin decoder was requested, fall back to decodebin
            if self.decoder != 'decodebin':
                print("WARNING: Could not obtain a sample with decoder '{}', "
                      "falling back to 'decodebin'...".format(self.decoder))
                sys.stdout.flush()

                # Clean up the failed pipeline. The wait for the stop is bounded, as it can wait forever for a stuck
                #   decoder thread
                runWithTimeout(self.pipeline.set_state, args=(Gst.State.NULL,), timeout=10)
                self.pipeline = None

                # Retry with decodebin
                self.decoder = 'decodebin'
                self.device = self.createGSTDevice()
                sample = self.pullFirstSample()

            if not sample:
                raise ValueError("Could not obtain sample.")

        buffer = sample.get_buffer()
        ret, map_info = buffer.map(Gst.MapFlags.READ)
        if not ret:
            raise ValueError("Could not obtain frame.")

        # Extract video information from caps
        caps = sample.get_caps()
        if not caps:
            raise ValueError("Sample caps are None.")
            
        structure = caps.get_structure(0)
        if not structure:
            raise ValueError("Could not determine frame shape.")
        
        # Get the total duration of the video
        self.duration = self.pipeline.query_duration(Gst.Format.TIME)[1]/Gst.SECOND
        
        # Extract width, height, and format, and create frame
        self.width = getStructureValue(structure, 'width')
        self.height = getStructureValue(structure, 'height')
        
        # Determine the frame shape, depending on whether the video is grayscale or color
        if self.video_format == 'GRAY8':
            self.frame_shape = (self.height, self.width)
        else:
            self.frame_shape = (self.height, self.width, 3)


        # Get the framerate
        framerate = getStructureFraction(structure, 'framerate')
        self.fps = framerate[1]/framerate[2]

        # Calculate total frames
        self.total_frames = int(self.duration*self.fps)

        # Keep the first frame for the first read (copied while the buffer is mapped, see read), so no frame
        #   of the file is skipped
        self.first_frame = np.ndarray(shape=self.frame_shape, buffer=map_info.data, dtype=np.uint8).copy()

        # Unmap the buffer
        buffer.unmap(map_info)

        return True
    
    
    def read(self):
        """ Read a frame from the video file. """

        # Return the first frame, which was pulled when the stream was initialized
        if self.first_frame is not None:

            frame = self.first_frame
            self.first_frame = None

            self.current_frame += 1

            return True, frame

        # Use timed try-pull to prevent indefinite blocking at end-of-stream or pipeline stalls.
        # 5-second timeout: long enough for I-frame decode after a flush seek, short enough to
        # detect true EOS (pipeline sends EOS event which unblocks try-pull-sample immediately).
        sample = self.device.emit("try-pull-sample", 5000 * Gst.MSECOND)

        # No frame before the end of the stream: the decoder stalled or failed, which is reported, as the rest of the
        #   file is not read
        if not sample:
            if not self.device.get_property("eos"):
                log.error("No frame from {} for 5 s before the end of the file (decoder stalled or failed)".format(
                    self.file_path))

            return False, None

        buffer = sample.get_buffer()
        ret, map_info = buffer.map(Gst.MapFlags.READ)

        if not ret:
            return ret, None

        # Copy the frame while the buffer is mapped. With the gst-python overrides the mapped data is a view
        #   of the buffer memory, which the pipeline reuses for the following frames after it is unmapped
        try:
            frame = np.ndarray(shape=self.frame_shape, buffer=map_info.data, dtype=np.uint8).copy()
        finally:
            buffer.unmap(map_info)

        self.current_frame += 1

        return ret, frame


    def restartVideo(self):

        # Set the cursor to the beginning of the video
        self.pipeline.seek_simple(Gst.Format.TIME, Gst.SeekFlags.FLUSH, 0)

        self.first_frame = None
        self.current_frame = 0

    
    def get(self, num):
        """ Simulate OpenCVs get method which returns video information. """


        if num == 3:
            return self.width

        elif num == 4:
            return self.height
        
        elif num == 5:
            return self.fps
        
        elif num == 7:
            return self.total_frames

        else:
            return None
        

    def set(self, num, value):
        """ Simulate OpenCVs set method which sets video information. """

        # Set the frame cursor to the given frame number
        if num == 1:

            self.pipeline.seek_simple(Gst.Format.TIME, Gst.SeekFlags.FLUSH, int((value/self.fps)*Gst.SECOND))
            self.first_frame = None
            self.current_frame = value
            
    

    def frameGenerator(self):
        """ Generator that yields frames from the next video file. """
        
        while True:

            frame = self.read()

            self.current_frame += 1

            if frame is not None:
                yield frame

            else:
                break

    def release(self):
        """ Release the video file. """
        try:
            # Try a graceful EOS first to nudge internal threads to exit
            bus = self.pipeline.get_bus()
            try:
                self.pipeline.send_event(Gst.Event.new_eos())
                # Wait briefly for EOS or ERROR
                if bus is not None:
                    bus.timed_pop_filtered(2 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
            except Exception:
                pass

            # Force to NULL and wait a short time for the state change
            self.pipeline.set_state(Gst.State.NULL)
            try:
                self.pipeline.get_state(2 * Gst.SECOND)
            except Exception:
                pass

        finally:
            # Drop our reference so the pipeline can be garbage-collected
            self.pipeline = None

    
    def get_state(self, gst_param):
        """ Get the state of the video file. """

        return self.pipeline.get_state(gst_param)



if __name__ == "__main__":

    # Test capture from a camera

    device_url = "rtsp://192.168.42.10:554/user=admin&password=&channel=1&stream=0.sdp"
    gst_decoder = "nvh264dec"
    video_file_dir = "/mnt/temp/test"

    gst_test = GstCaptureTest(device_url, gst_decoder, video_format='BGR', video_file_dir=video_file_dir, 
                              nframes=300, segment_duration_sec=10)
    gst_test.startCapture()
    gst_test.stop()


    ### EXIT ###
    
    sys.exit()

    ###

    #### Test capture from a video file

    video_file_path = "/mnt/RMS_data/CapturedFiles/CAWE01_20240530_015840_497533/video_00001.mkv"

    gst_video_file = GstVideoFile(video_file_path, decoder='nvh264dec')

    # Print the video information
    print("Video information:")
    print("Width: ", gst_video_file.width)
    print("Height: ", gst_video_file.height)
    print("Duration: ", gst_video_file.duration, " seconds")
    print("FPS: ", gst_video_file.fps)
    print("Total frames: ", gst_video_file.total_frames)


    # Restart the video to the beginning
    gst_video_file.restartVideo()


    # Go through the video a few times
    for _ in range(3):

        gst_video_file.restartVideo()

        count = 0
        for frame in gst_video_file.frameGenerator():
            #print(count)
            count += 1
            #print(frame)
            #cv2.imshow("frame", frame)
            #cv2.waitKey(1)

    gst_video_file.release()
