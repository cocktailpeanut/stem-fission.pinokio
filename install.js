module.exports = {
  requires: {
    bundle: "ai"
  },
  run: [
    {
      method: "shell.run",
      params: {
        venv: "env",
        venv_python: "3.12",
        path: "app",
        message: [
          // The build that fits the GPU. cu126 is for the GTX 900 and 10 series, which newer CUDA builds dropped.
          "uv pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/{{platform === 'darwin' ? 'cpu' : gpu === 'nvidia' ? (/^sm_[56]/.test(gpu_target) ? 'cu126' : 'cu128') : gpu === 'amd' && platform === 'linux' ? 'rocm7.2' : 'cpu'}}",
          "uv pip install -r requirements.txt"
        ]
      }
    },
    // The Fast model (1.8 GB). The app downloads the Best model when it is first used.
    {
      method: "shell.run",
      params: {
        path: "app",
        message: "hf download facebook/stem-fission --include \"stem-fission-v1-Small-*.pt\" --local-dir weights"
      }
    }
  ]
}
