# Get location of the script

if [ -L $0 ] ; then
    DIR=$(dirname $(readlink -f $0)) ;
else
    DIR=$(dirname $0) ;
fi ;

DIR=$(realpath $DIR)


# Get full path of Desktop. The directory has another name if the system is not in English
DESKTOP=~/Desktop
if [ ! -d "$DESKTOP" ] && command -v xdg-user-dir > /dev/null; then
    DESKTOP="$(xdg-user-dir DESKTOP)"
fi

# xdg-user-dir gives the home directory if there is no Desktop
if [ ! -d "$DESKTOP" ] || [ "$DESKTOP" -ef ~ ]; then
    echo "No Desktop directory was found, the links to the RMS scripts were not created."
    exit 0
fi

DESKTOP="$(realpath "$DESKTOP")"

# Create links to scripts, so they can be updated
ln -sf $DIR/CMNbinViewer_env.sh "$DESKTOP"/CMNbinViewer.sh
ln -sf $DIR/DownloadOpenVPNconfig.sh "$DESKTOP"/.
ln -sf $DIR/RMS_FirstRun.sh "$DESKTOP"/.
ln -sf $DIR/RMS_ShowLiveStream.sh "$DESKTOP"/.
ln -sf $DIR/RMS_StartCapture.sh "$DESKTOP"/.
ln -sf $DIR/RMS_Update.sh "$DESKTOP"/.
cp $DIR/TunnelIPCamera.sh "$DESKTOP"/.


