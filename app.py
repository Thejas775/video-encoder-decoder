import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import subprocess
import shutil
import hashlib

st.set_page_config(page_title="Video Watermark", page_icon="🔒", layout="wide")

st.title("Invisible Video Watermarking")
st.caption("Embed and verify invisible watermarks in your videos")

# Sidebar navigation
mode = st.sidebar.radio("Mode", ["Encode Watermark", "Verify Watermark"])

# Constants
BLOCK_SIZE = 8
WATERMARK_STRENGTH = 25  # Strength of watermark embedding


def key_to_pattern(secret_key, length=64):
    """Convert secret key to a repeatable bit pattern using hash."""
    # Create deterministic pattern from key
    hash_bytes = hashlib.sha256(secret_key.encode()).digest()
    bits = []
    for byte in hash_bytes:
        for i in range(8):
            bits.append((byte >> (7 - i)) & 1)
    return bits[:length]


def embed_watermark_dct(frame, secret_key):
    """Embed watermark using DCT coefficients."""
    # Work on a copy
    watermarked = frame.copy().astype(np.float32)

    # Convert to YCrCb - embed in Y channel (luminance)
    if len(watermarked.shape) == 3:
        ycrcb = cv2.cvtColor(watermarked, cv2.COLOR_BGR2YCrCb)
        y_channel = ycrcb[:, :, 0]
    else:
        y_channel = watermarked

    h, w = y_channel.shape
    pattern = key_to_pattern(secret_key)
    pattern_idx = 0

    # Process 8x8 blocks
    for i in range(0, h - BLOCK_SIZE, BLOCK_SIZE * 2):
        for j in range(0, w - BLOCK_SIZE, BLOCK_SIZE * 2):
            if pattern_idx >= len(pattern):
                pattern_idx = 0

            # Get block and apply DCT
            block = y_channel[i:i+BLOCK_SIZE, j:j+BLOCK_SIZE]
            dct_block = cv2.dct(block)

            # Embed bit in mid-frequency coefficient (4,3) and (3,4)
            bit = pattern[pattern_idx]

            # Modify coefficient based on bit value
            if bit == 1:
                dct_block[4, 3] = abs(dct_block[4, 3]) + WATERMARK_STRENGTH
                dct_block[3, 4] = abs(dct_block[3, 4]) + WATERMARK_STRENGTH
            else:
                dct_block[4, 3] = -abs(dct_block[4, 3]) - WATERMARK_STRENGTH
                dct_block[3, 4] = -abs(dct_block[3, 4]) - WATERMARK_STRENGTH

            # Inverse DCT
            y_channel[i:i+BLOCK_SIZE, j:j+BLOCK_SIZE] = cv2.idct(dct_block)
            pattern_idx += 1

    # Reconstruct image
    if len(watermarked.shape) == 3:
        ycrcb[:, :, 0] = y_channel
        watermarked = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    else:
        watermarked = y_channel

    # Clip to valid range and convert back to uint8
    watermarked = np.clip(watermarked, 0, 255).astype(np.uint8)
    return watermarked


def extract_watermark_dct(frame, secret_key):
    """Extract and verify watermark from frame."""
    frame = frame.astype(np.float32)

    # Convert to YCrCb
    if len(frame.shape) == 3:
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y_channel = ycrcb[:, :, 0]
    else:
        y_channel = frame

    h, w = y_channel.shape
    expected_pattern = key_to_pattern(secret_key)

    extracted_bits = []
    pattern_idx = 0
    matches = 0
    total = 0

    # Process 8x8 blocks
    for i in range(0, h - BLOCK_SIZE, BLOCK_SIZE * 2):
        for j in range(0, w - BLOCK_SIZE, BLOCK_SIZE * 2):
            if pattern_idx >= len(expected_pattern):
                break

            # Get block and apply DCT
            block = y_channel[i:i+BLOCK_SIZE, j:j+BLOCK_SIZE]
            dct_block = cv2.dct(block)

            # Extract bit from coefficient
            coef_sum = dct_block[4, 3] + dct_block[3, 4]
            extracted_bit = 1 if coef_sum > 0 else 0
            extracted_bits.append(extracted_bit)

            # Compare with expected
            if extracted_bit == expected_pattern[pattern_idx]:
                matches += 1
            total += 1
            pattern_idx += 1

        if pattern_idx >= len(expected_pattern):
            break

    if total == 0:
        return 0.0, []

    confidence = matches / total
    return confidence, extracted_bits


def extract_frames(video_path):
    """Extract all frames from a video."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    cap.release()
    return frames, fps, width, height


def encode_watermark(frames, secret_key):
    """Encode watermark into each frame."""
    watermarked_frames = []
    for frame in frames:
        wm_frame = embed_watermark_dct(frame, secret_key)
        watermarked_frames.append(wm_frame)
    return watermarked_frames


def reassemble_video(frames, fps, output_path, audio_path=None):
    """Reassemble frames into video using PNG intermediate for quality."""
    if not frames:
        return False

    # Create temp directory for PNG frames
    temp_dir = tempfile.mkdtemp()

    try:
        # Save frames as PNG (lossless)
        for i, frame in enumerate(frames):
            frame_path = os.path.join(temp_dir, f'frame_{i:06d}.png')
            cv2.imwrite(frame_path, frame)

        # Use ffmpeg to create video from PNG sequence
        frame_pattern = os.path.join(temp_dir, 'frame_%06d.png')

        if audio_path and os.path.exists(audio_path):
            cmd = [
                'ffmpeg', '-y',
                '-framerate', str(fps),
                '-i', frame_pattern,
                '-i', audio_path,
                '-c:v', 'libx264',
                '-crf', '18',
                '-preset', 'slow',
                '-pix_fmt', 'yuv420p',
                '-c:a', 'aac',
                '-shortest',
                output_path
            ]
        else:
            cmd = [
                'ffmpeg', '-y',
                '-framerate', str(fps),
                '-i', frame_pattern,
                '-c:v', 'libx264',
                '-crf', '18',
                '-preset', 'slow',
                '-pix_fmt', 'yuv420p',
                output_path
            ]

        result = subprocess.run(cmd, capture_output=True)
        return result.returncode == 0
    except Exception as e:
        return False
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def extract_audio(video_path, audio_path):
    """Extract audio from video using ffmpeg."""
    try:
        subprocess.run([
            'ffmpeg', '-y',
            '-i', video_path,
            '-vn',
            '-acodec', 'aac',
            audio_path
        ], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


# ============ ENCODE MODE ============
if mode == "Encode Watermark":
    st.header("Encode Watermark")
    st.write("Upload a video and embed your secret key invisibly into every frame.")

    col1, col2 = st.columns([2, 1])

    with col1:
        uploaded_file = st.file_uploader("Upload Video", type=['mp4', 'avi', 'mov', 'mkv'])

    with col2:
        secret_key = st.text_input(
            "Secret Key",
            type="password",
            help="Your secret watermark key (any length)"
        )

    if uploaded_file and secret_key:
        if st.button("Encode Watermark", type="primary"):
            with st.spinner("Processing video..."):
                # Save uploaded file to temp
                temp_input = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
                temp_input.write(uploaded_file.read())
                temp_input.close()

                # Extract audio
                temp_audio = tempfile.NamedTemporaryFile(suffix='.aac', delete=False)
                temp_audio.close()
                has_audio = extract_audio(temp_input.name, temp_audio.name)

                # Extract frames
                progress_text = st.empty()
                progress_bar = st.progress(0)

                progress_text.text("Extracting frames...")
                frames, fps, width, height = extract_frames(temp_input.name)
                progress_bar.progress(25)

                if not frames:
                    st.error("Could not extract frames from video.")
                else:
                    # Encode watermark
                    progress_text.text(f"Encoding watermark into {len(frames)} frames...")
                    watermarked_frames = encode_watermark(frames, secret_key)
                    progress_bar.progress(60)

                    # Verify watermark on raw frames (before video encoding)
                    progress_text.text("Verifying watermark on frames...")
                    confidence, _ = extract_watermark_dct(watermarked_frames[0], secret_key)
                    if confidence > 0.7:
                        st.success(f"Pre-encode check passed! Confidence: {confidence*100:.1f}%")
                    else:
                        st.error(f"Pre-encode check FAILED: Confidence only {confidence*100:.1f}%")
                    progress_bar.progress(75)

                    # Reassemble video
                    progress_text.text("Reassembling video...")
                    temp_output = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
                    temp_output.close()

                    audio_file = temp_audio.name if has_audio else None
                    success = reassemble_video(watermarked_frames, fps, temp_output.name, audio_file)
                    progress_bar.progress(90)

                    if success:
                        progress_text.text("Verifying final video...")

                        # Verify watermark in output video
                        verify_frames, _, _, _ = extract_frames(temp_output.name)
                        if verify_frames:
                            conf, _ = extract_watermark_dct(verify_frames[0], secret_key)
                            progress_text.text("Done!")

                            if conf > 0.6:
                                st.success(f"Watermark encoded and verified! Final confidence: {conf*100:.1f}%")
                            else:
                                st.warning(f"Watermark may be degraded after encoding. Confidence: {conf*100:.1f}%")

                        progress_bar.progress(100)

                        # Show stats
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Frames", len(frames))
                        col2.metric("FPS", f"{fps:.1f}")
                        col3.metric("Resolution", f"{width}x{height}")

                        # Download button
                        with open(temp_output.name, 'rb') as f:
                            st.download_button(
                                "Download Watermarked Video",
                                f.read(),
                                file_name=f"watermarked_{uploaded_file.name}",
                                mime="video/mp4"
                            )
                    else:
                        st.error("Failed to reassemble video.")

                    # Cleanup
                    os.unlink(temp_output.name)

                os.unlink(temp_input.name)
                if has_audio:
                    os.unlink(temp_audio.name)

    elif uploaded_file and not secret_key:
        st.info("Enter a secret key to encode.")
    elif not uploaded_file:
        st.info("Upload a video to get started.")


# ============ VERIFY MODE ============
elif mode == "Verify Watermark":
    st.header("Verify Watermark")
    st.write("Check if a video contains your watermark.")

    col1, col2 = st.columns([2, 1])

    with col1:
        uploaded_file = st.file_uploader("Upload Video to Verify", type=['mp4', 'avi', 'mov', 'mkv'])

    with col2:
        expected_key = st.text_input(
            "Secret Key to Check",
            type="password",
            help="The key you used when encoding"
        )

    if uploaded_file and expected_key:
        if st.button("Verify Watermark", type="primary"):
            with st.spinner("Analyzing video..."):
                # Save uploaded file to temp
                temp_input = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False)
                temp_input.write(uploaded_file.read())
                temp_input.close()

                # Extract frames
                frames, fps, width, height = extract_frames(temp_input.name)

                if not frames:
                    st.error("Could not extract frames from video.")
                else:
                    # Sample frames for verification
                    num_samples = min(10, len(frames))
                    step = max(1, len(frames) // num_samples)
                    sample_indices = list(range(0, len(frames), step))[:num_samples]

                    confidences = []
                    for idx in sample_indices:
                        conf, _ = extract_watermark_dct(frames[idx], expected_key)
                        confidences.append(conf)

                    avg_confidence = np.mean(confidences)
                    max_confidence = np.max(confidences)

                    st.subheader("Results")

                    # Determine if watermark is present
                    if avg_confidence > 0.65:
                        st.success("Watermark VERIFIED - This video contains your watermark!")
                    elif avg_confidence > 0.55:
                        st.warning("Watermark LIKELY present but degraded.")
                    else:
                        st.error("Watermark NOT detected or wrong key.")

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Avg Confidence", f"{avg_confidence*100:.1f}%")
                    col2.metric("Max Confidence", f"{max_confidence*100:.1f}%")
                    col3.metric("Frames Checked", num_samples)

                    # Show per-frame confidence
                    with st.expander("Per-frame confidence"):
                        for i, (idx, conf) in enumerate(zip(sample_indices, confidences)):
                            bar_color = "🟢" if conf > 0.65 else "🟡" if conf > 0.55 else "🔴"
                            st.text(f"{bar_color} Frame {idx}: {conf*100:.1f}%")

                os.unlink(temp_input.name)
    elif uploaded_file and not expected_key:
        st.info("Enter the secret key to check for.")
    else:
        st.info("Upload a video to verify.")


# Footer
st.sidebar.markdown("---")
st.sidebar.caption("Custom DCT-based watermarking")
