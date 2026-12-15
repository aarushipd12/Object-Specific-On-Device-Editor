import sys, torch
from mobile_sam import sam_model_registry

class ImageEncoderONNX(torch.nn.Module):
    def __init__(self, sam):
        super().__init__()
        self.sam = sam

    def forward(self, image):  # [1,3,H,W], RGB float 0-255, long side 1024
        return self.sam.image_encoder(self.sam.preprocess(image))

ckpt, out = sys.argv[1], sys.argv[2]
model = ImageEncoderONNX(sam_model_registry["vit_t"](checkpoint=ckpt)).eval()
torch.onnx.export(
    model, torch.rand(1, 3, 683, 1024) * 255, out,
    input_names=["image"], output_names=["image_embeddings"],
    dynamic_axes={"image": {2: "h", 3: "w"}},
    opset_version=16, dynamo=False)
