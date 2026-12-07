#!/bin/bash
# Download the model weights into weights/ and the third-party code into third_party/ (the layout configs/mundo.json
# expects).
set -e
cd "$(dirname "$0")/.."

# Mundo renderer: LoRA for MiniMax-H3
hf download Luo-Yihang/Mundo mundo_lora.safetensors --local-dir weights

# MiniMax-H3: video transformer, VAEs and text encoder
hf download Comfy-Org/MiniMax-H3 \
    diffusion_models/minimax_h3_ref2va_bf16.safetensors \
    vae/minimax_h3_video_vae_fp16.safetensors vae/minimax_h3_audio_vae_fp32.safetensors \
    text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors --local-dir weights/MiniMax-H3
hf download Qwen/Qwen3-VL-32B-Instruct --exclude "*.safetensors" --local-dir weights/Qwen3-VL-32B-Instruct
hf download Qwen/Qwen3-VL-8B-Instruct --local-dir weights/Qwen3-VL-8B-Instruct

# Reconstruction: Pi3X, SAM 3, Boxer
hf download yyfz233/Pi3X --local-dir weights/Pi3X
hf download facebook/sam3 --local-dir weights/sam3
hf download facebook/boxer boxernet_hw960in2x6d768-c88128f8.ckpt dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth \
    owlv2-base-patch16-ensemble.pt --local-dir weights/boxer
clone_source() {
    local url=$1 destination=$2 existing
    if [ -e "$destination/.git" ]; then
        existing=$(git -C "$destination" rev-parse --show-toplevel)
        if [ "$existing" = "$(cd "$destination" && pwd -P)" ]; then
            printf 'Using existing checkout in %s\n' "$destination"
            return
        fi
    fi
    git clone "$url" "$destination"
}
clone_source https://github.com/yyfz/Pi3 third_party/Pi3
clone_source https://github.com/facebookresearch/boxer third_party/boxer
