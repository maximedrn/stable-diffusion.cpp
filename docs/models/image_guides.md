# Image guides

`sd-server` can prepare source-aligned ControlNet maps with COCO Keypoint
R-CNN, ControlNet v1.1 HED, and Depth Anything V2 Small. The optional server
endpoint runs the ONNX checkpoints with the CPU execution provider.

## Model files

| Component | File in `SD_GUIDE_MODEL_DIR` | Required for |
|---|---|---|
| Keypoint R-CNN COCO V1 | `pose.onnx` | Both selections |
| [ControlNet v1.1 HED](https://huggingface.co/lllyasviel/Annotators) | `softedge.onnx` | `guides=all` |
| [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) | `depth.onnx` | `guides=all` |

The files must expose a float32 RGB input named `image` with shape
`[1, 3, H, W]` and variable height and width. Supply checkpoints with these
float32 output tensors:

| File | Input values | Outputs |
|---|---|---|
| `pose.onnx` | RGB in `[0, 1]` | `scores [N]`, `keypoints [N, 17, 3]`, `keypoint_scores [N, 17]`, for up to five people. Coordinates are in input pixels. |
| `softedge.onnx` | RGB in `[0, 255]` | `softedge [1, 1, H, W]` edge probabilities |
| `depth.onnx` | ImageNet-normalized RGB, with both sides multiples of 14 | `depth [1, H, W]` relative inverse depth |

## Usage

### API

Configure CMake with `-DSD_SERVER_IMAGE_GUIDES=ON` and
`-DSD_GUIDE_ORT_ROOT=<ONNX Runtime 1.26.0 distribution directory>`. Build the
`sd-server` target. Windows copies the runtime DLL next to the executable.
On Unix, make ONNX Runtime available to the system dynamic linker.

Set `SD_GUIDE_MODEL_DIR` to your ONNX model directory and configure a
server API key or a dedicated `SD_GUIDE_API_KEY` for the guide endpoint.
From the build directory on Linux or macOS:

```sh
SD_GUIDE_MODEL_DIR=/path/to/guides ./bin/sd-server --api-key-file /path/to/keys
```

On Windows PowerShell:

```powershell
$env:SD_GUIDE_MODEL_DIR = 'C:\path\to\guides'
.\bin\Release\sd-server.exe --api-key-file 'C:\path\to\keys'
```

The endpoint accepts the source image as the raw request body.

```sh
curl -H "Authorization: Bearer $GUIDE_KEY" -H "Content-Type: image/png" \
  --data-binary @photo.png 'http://127.0.0.1:1234/sdcpp/v1/image_guides?guides=all'
```

The JSON response has base64 PNG fields `pose`, `softedge`, and `depth`.
`pose` is null when there is no usable skeleton. With `guides=pose` the
response contains only `pose`. The brightest depth values are closest.

## Notes and limitations

Uploads are limited to 16 MiB, 4,194,304 decoded pixels, and 8,192 pixels
per side. One upload or computation occupies the annotation slot at a time.
Model sessions are created on first use and reused by later requests.
WebP inputs require a server build with WebP enabled.
