# Stem Fission

[![Install with Pinokio](https://badges.pinokio.co/install.svg)](https://pinokio.co/resolve?url=https://github.com/cocktailpeanut/stem-fission.pinokio)

Split any song into **vocals, drums, bass and other instruments** on your own computer. An unofficial, minimal web UI for Meta's [Stem Fission](https://github.com/facebookresearch/stem-fission), built to run with little GPU memory.

![A song split into vocals, drums, bass and other, each with its own waveform, mute, solo and volume](screenshot.png)

- Drop in a song (any format FFmpeg can read, up to 30 minutes)
- Listen to the stems in sync, with mute, solo and volume for each
- Download single stems or a zip, as WAV (32-bit float, 44.1 kHz) or MP3 (320 kbps)

## Use it

1. In Pinokio, click **Install**. This downloads PyTorch and the Fast model (1.8 GB).
2. Click **Start**. The app opens when it is ready.
3. Pick a quality, then drop a song on the page.

| Quality | Model | Download | Live GPU memory |
|---|---|---|---|
| **Fast** | `v1-Small` | 1.8 GB, during install | about 1 GB |
| **Best** | `v1-Large` | 4.1 GB, on first use | about 2 GB |

GPU memory is the measured peak of live tensors: both models on an Apple GPU, and Fast also on an NVIDIA GPU, with about the same result. Expect some more in practice, because PyTorch and the driver reserve extra.

Best is far slower than Fast. It makes three passes over the song on NVIDIA and AMD GPUs and one on Macs. It is turned off when there is no supported GPU.

Use the sun or moon button at the top right to switch between the light and dark themes. The app remembers your choice.

The app keeps only the latest song. Its stems are deleted when you start another song or restart the app, so download what you want to keep.

**Update** gets the latest version. **Reset** deletes the installed packages, the models and the latest stems.

### Supported computers

| | GPU | Without a supported GPU |
|---|---|---|
| Windows | NVIDIA | CPU, Fast only |
| Linux | NVIDIA, or AMD through ROCm | CPU, Fast only |
| macOS | Apple silicon, macOS 14 or later | Intel Macs are not supported |

**Tested so far:** Apple silicon (M1 Max), and Fast on Windows with an NVIDIA RTX A4500. Best on Windows, and Linux and AMD in general, are set up but not yet tested. Please open an issue with your `logs` folder if something fails.

### How it saves memory

`app/engine.py` runs the official networks with two changes that do not alter the result: layers process bands and frames in slices, and only the network in use stays on the GPU.

## API

The examples use port 42000; use the address shown in Pinokio. One song is processed at a time, and starting another while one is running returns `409`.

| Request | Purpose |
|---|---|
| `POST /api/separate?name=song.mp3&quality=fast` | Start. The body is the audio file. `quality` is `fast` or `best`. |
| `GET /api/job` | The current or last job. `status` ends as `done`, `error` or `cancelled`. |
| `POST /api/cancel` | Stop the current job. |
| `GET /api/stems/{id}/{stem}.{wav\|mp3}` | One stem: `vocals`, `drums`, `bass` or `other`. |
| `GET /api/stems/{id}/all.zip?format=wav` | All stems. `format` is `wav` or `mp3`. |

### Curl

```bash
URL=http://127.0.0.1:42000
curl -X POST --data-binary @song.mp3 "$URL/api/separate?name=song.mp3&quality=fast"
curl "$URL/api/job"   # repeat until status is "done", then use its id
curl -o vocals.wav "$URL/api/stems/JOB_ID/vocals.wav"
```

### Python

```python
import time, requests

url = "http://127.0.0.1:42000"
with open("song.mp3", "rb") as song:
    requests.post(f"{url}/api/separate", params={"name": "song.mp3"}, data=song).raise_for_status()
while (job := requests.get(f"{url}/api/job").json())["status"] not in ("done", "error", "cancelled"):
    time.sleep(1)
if job["status"] != "done":
    raise SystemExit(job["error"] or job["status"])
with open("vocals.wav", "wb") as file:
    file.write(requests.get(f"{url}/api/stems/{job['id']}/vocals.wav").content)
```

### JavaScript (Node.js)

```javascript
import { readFile, writeFile } from "node:fs/promises"

const url = "http://127.0.0.1:42000"
await fetch(`${url}/api/separate?name=song.mp3`, { method: "POST", body: await readFile("song.mp3") })
let job
do {
  await new Promise(resolve => setTimeout(resolve, 1000))
  job = await (await fetch(`${url}/api/job`)).json()
} while (!["done", "error", "cancelled"].includes(job.status))
if (job.status !== "done") throw new Error(job.error ?? job.status)
const stem = await fetch(`${url}/api/stems/${job.id}/vocals.wav`)
await writeFile("vocals.wav", Buffer.from(await stem.arrayBuffer()))
```

## License and credits

This project is under the [MIT license](LICENSE). The bundled Archivo font is under the [SIL Open Font License](app/static/fonts/OFL.txt).

Model, inference code and icon by Meta, under the [MIT license](https://github.com/facebookresearch/stem-fission/blob/main/LICENSE). This is an unofficial interface.
