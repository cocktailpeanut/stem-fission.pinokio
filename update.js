module.exports = {
  run: [{
    method: "shell.run",
    params: {
      message: "git pull"
    }
  }, {
    method: "shell.run",
    params: {
      venv: "env",
      path: "app",
      message: [
        // The build that fits the GPU. cu126 is for the GTX 900 and 10 series, which newer CUDA builds dropped.
        "uv pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/{{platform === 'darwin' ? 'cpu' : gpu === 'nvidia' ? (/^sm_[56]/.test(gpu_target) ? 'cu126' : 'cu128') : gpu === 'amd' && platform === 'linux' ? 'rocm7.2' : 'cpu'}}",
        "uv pip install -r requirements.txt"
      ]
    }
  }]
}
