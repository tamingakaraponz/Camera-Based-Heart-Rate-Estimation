// Opening the webcam and (where the browser allows it) freezing its automatic settings.
// iPPG reads tiny colour changes in the skin; if the camera keeps re-adjusting
// exposure or white balance, those adjustments look like a "pulse" too.

export const CAMERA_REQUEST = {
  audio: false,
  video: {
    facingMode: "user",
    width: { ideal: 640 },
    height: { ideal: 480 },
    frameRate: { ideal: 30 },
  },
};

export async function startCamera(video) {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("เบราว์เซอร์นี้เปิดกล้องไม่ได้ (ต้องเปิดผ่าน https หรือ localhost)");
  }
  const stream = await navigator.mediaDevices.getUserMedia(CAMERA_REQUEST);
  video.srcObject = stream;
  await video.play();
  const track = stream.getVideoTracks()[0];
  return { stream, track, settings: track.getSettings() };
}

export function stopCamera(stream) {
  stream?.getTracks().forEach((track) => track.stop());
}

/**
 * Try to stop the camera from re-adjusting brightness and colour while measuring.
 * Called once after a few seconds, when auto-exposure has settled on the face.
 * Returns a short list of what was locked (shown on screen), e.g. ["exposure"].
 */
export async function lockCameraSettings(track) {
  const capabilities = track.getCapabilities ? track.getCapabilities() : {};
  const locked = [];
  // One setting per call: a camera that refuses one (or does not have it) must not
  // stop the others from being locked. Focus is included because a hunting lens
  // changes the image just like exposure does.
  for (const [mode, label] of [["exposureMode", "exposure"], ["whiteBalanceMode", "white balance"], ["focusMode", "focus"]]) {
    const modes = capabilities[mode];
    if (!Array.isArray(modes)) continue;
    // "manual" freezes at the current value; focus has no "manual" on some cameras but offers "fixed".
    const target = ["manual", "fixed"].find((value) => modes.includes(value));
    if (!target) continue;
    try {
      await track.applyConstraints({ advanced: [{ [mode]: target }] });
      locked.push(label);
    } catch (error) {
      console.warn(`could not lock ${label}:`, error);
    }
  }
  return locked;
}
