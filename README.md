# Trip Reporter 🍄✨

**Turn your reality into a realistic psychedelic experience.**

Trip Reporter is a high-performance video processing tool that transforms standard footage into a depth-aware psychedelic simulation. By leveraging **Computer Vision (Monocular Depth Estimation)** and **GPU Acceleration (Apple Metal/MPS)**, it applies realistic visual and auditory distortions that mimic the effects of a psychedelic trip.

## 🚀 Features

*   **Depth-Aware Hallucinations**: Uses a state-of-the-art AI depth model (`Depth Anything`) so that effects "stick" to surfaces (walls breathe, floors drift) rather than just warping the screen flatly.
*   **Realistic Visual Effects**:
    *   **Breathing**: Surfaces expand and contract rhythmically.
    *   **Drifting**: Textures flow and melt like liquid.
    *   **Tracers**: Moving objects leave trails of light.
    *   **Geometry**: Subtle geometric overlays and recursive patterns.
*   **Immersive Audio Processing**: Automatically extracts audio, adds delay/echo/reverb to simulate auditory distortions, and stitches it back to the video.
*   **GPU Accelerated**: Built on **PyTorch** and **FFmpeg**. Fully optimized for Apple Silicon (M1/M2/M3) using Metal Performance Shaders (MPS) for fast rendering.
*   **Smart Trimming**: Automatically handles long videos by trimming them to the first 2 minutes (customizable) using hardware-accelerated transcoding.

## 📦 Installation

### Prerequisites
1.  **Python 3.10+**
2.  **FFmpeg** (Required for video reading/writing and audio processing)

```bash
# MacOS (Homebrew)
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg
```

### Setup

1.  Clone the repository:
    ```bash
    git clone https://github.com/yourusername/trip-reporter.git
    cd trip-reporter
    ```

2.  Create a virtual environment:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## 🎬 Usage

Place your source video in the project folder (supports `.mp4`, `.mov`, etc.).

### Basic Run
Run the simulation with specific effects enabled:

```bash
python trip_sim.py --input video.mp4 --breathing --drifting
```

### The "Full Trip" (All Effects)
Enable the entire stack for the most intense experience:

```bash
python trip_sim.py --input video.mp4 --breathing --drifting --tracers --geometry
```

### Output
The script will generate:
1.  `output_trip.mp4`: The silent visual render.
2.  `output_trip_final.mp4`: The final video merged with the processed trippy audio.

## 🎛️ Effect Guide

| Flag | Description |
| :--- | :--- |
| `--breathing` | **Spatial Warping**. Uses the depth map to push/pull objects towards the camera. Simulates the environment "breathing" in a 4-second cycle. |
| `--drifting` | **Texture Flow**. Uses a sine-wave distortion field masked by depth. Causes patterns on surfaces (grass, wood, rugs) to flow like rivers. |
| `--tracers` | **Time Blending**. Adds a decay trail to moving objects. High-motion scenes become blurry and dream-like. |
| `--geometry` | **Cortical Patterns**. Applies a subtle Log-Polar warp overlay. Simulates the geometric lattice structures often seen on surfaces. |

## 🛠️ Technical Details

**Pipeline Architecture:**
1.  **Input Handling**: Automatic `.mov` to `.mp4` conversion and duration trimming (max 120s).
2.  **Depth Estimation**: Input frames are fed into the `LiheYoung/depth-anything-small-hf` model to generate a per-pixel depth map.
3.  **GPU Rendering**:
    *   Coordinate grids are pre-allocated in VRAM.
    *   All warping (breathing/drifting) is performed using PyTorch `grid_sample` on the GPU.
    *   Effect intensity is modulated over time (Ramp Up -> Peak -> Ramp Down).
4.  **Audio Post-Processing**: FFmpeg applies a filter chain (`aecho` + `areverb`) to the audio track and muxes it with the result.

## ⚠️ Requirements
*   **VRAM**: ~2GB+ recommended.
*   **Storage**: FFmpeg generates intermediate files, so ensure you have free disk space.

---
*Created for the psychonaut in all of us.* 👁️

