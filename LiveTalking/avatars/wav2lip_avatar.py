###############################################################################
#  Copyright (C) 2024 LiveTalking@lipku https://github.com/lipku/LiveTalking
#  email: lipku@foxmail.com
# 
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#  
#       http://www.apache.org/licenses/LICENSE-2.0
# 
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
###############################################################################
#
#  Wav2Lip 数字人 — 迁移自 lipreal.py + lipasr.py
#

import math
import torch
import numpy as np

import os
import time
import cv2
import glob
import pickle
import json

import queue
from queue import Queue
from threading import Thread, Event
import torch.multiprocessing as mp

from avatars.audio_features.mel import MelASR
import asyncio
from av import AudioFrame, VideoFrame
from avatars.wav2lip.models import Wav2Lip
from avatars.base_avatar import BaseAvatar

from tqdm import tqdm
from utils.logger import logger
from utils.image import read_imgs, mirror_index
from utils.device import initialize_device
from registry import register

device = initialize_device()
logger.info('Using {} for inference.'.format(device))

def _load(checkpoint_path):
    if device == 'cuda':
        checkpoint = torch.load(checkpoint_path)
    else:
        checkpoint = torch.load(checkpoint_path,
                                map_location=lambda storage, loc: storage)
    return checkpoint

def load_model(path):
    model = Wav2Lip()
    logger.info("Load checkpoint from: {}".format(path))
    checkpoint = _load(path)
    s = checkpoint["state_dict"]
    new_s = {}
    for k, v in s.items():
        new_s[k.replace('module.', '')] = v
    model.load_state_dict(new_s)

    model = model.to(device)
    return model.eval()

def _read_bank(avatar_dir):
    full_imgs_path = os.path.join(avatar_dir, "full_imgs")
    face_imgs_path = os.path.join(avatar_dir, "face_imgs")
    coords_path = os.path.join(avatar_dir, "coords.pkl")
    with open(coords_path, 'rb') as f:
        coord_list_cycle = pickle.load(f)
    input_img_list = glob.glob(os.path.join(full_imgs_path, '*.[jpJP][pnPN]*[gG]'))
    input_img_list = sorted((x for x in input_img_list if os.path.splitext(os.path.basename(x))[0].isdigit()), key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    frame_list_cycle = read_imgs(input_img_list)
    input_face_list = glob.glob(os.path.join(face_imgs_path, '*.[jpJP][pnPN]*[gG]'))
    input_face_list = sorted((x for x in input_face_list if os.path.splitext(os.path.basename(x))[0].isdigit()), key=lambda x: int(os.path.splitext(os.path.basename(x))[0]))
    face_list_cycle = read_imgs(input_face_list)
    if not frame_list_cycle or len(frame_list_cycle) != len(face_list_cycle) or len(frame_list_cycle) != len(coord_list_cycle):
        raise ValueError(f"Incomplete avatar bank: {avatar_dir}")
    if any(frame is None for frame in frame_list_cycle + face_list_cycle):
        raise ValueError(f"Unreadable avatar frame: {avatar_dir}")
    return frame_list_cycle, face_list_cycle, coord_list_cycle


def load_avatar(avatar_id):
    avatar_path = f"./data/avatars/{avatar_id}"
    frame_list_cycle, face_list_cycle, coord_list_cycle = _read_bank(avatar_path)
    expressions = {"neutral": (frame_list_cycle, face_list_cycle, coord_list_cycle)}
    bank_paths = {"neutral": avatar_path}
    expr_root = os.path.join(avatar_path, "expressions")
    if os.path.isdir(expr_root):
        for name in sorted(os.listdir(expr_root)):
            sub = os.path.join(expr_root, name)
            if (
                os.path.isdir(sub)
                and os.path.isfile(os.path.join(sub, "coords.pkl"))
                and os.path.isdir(os.path.join(sub, "full_imgs"))
                and os.path.isdir(os.path.join(sub, "face_imgs"))
            ):
                expressions[name] = _read_bank(sub)
                bank_paths[name] = sub
                logger.info(f"Loaded expression bank '{name}' ({len(expressions[name][0])} frames) for {avatar_id}")
    motion_settings = {}
    for name in expressions:
        manifest = os.path.join(bank_paths[name], "motion.json")
        if os.path.isfile(manifest):
            with open(manifest, encoding="utf-8") as f:
                motion_settings[name] = json.load(f)
    return frame_list_cycle, face_list_cycle, coord_list_cycle, expressions, motion_settings

@torch.no_grad()
def warm_up(batch_size,model,modelres):
    # 预热函数
    logger.info('warmup model...')
    img_batch = torch.ones(batch_size, 6, modelres, modelres).to(device)
    mel_batch = torch.ones(batch_size, 1, 80, 16).to(device)
    model(mel_batch, img_batch)

@register("avatar", "wav2lip")
class LipReal(BaseAvatar):
    @torch.no_grad()
    def __init__(self, opt, model, avatar):
        super().__init__(opt)

        #self.fps = opt.fps # 20 ms per frame
        
        # self.batch_size = opt.batch_size
        # self.idx = 0
        # self.res_frame_queue = Queue(self.batch_size*2)
        self.model = model

        if isinstance(avatar, (tuple, list)) and len(avatar) >= 4:
            self.frame_list_cycle, self.face_list_cycle, self.coord_list_cycle, self.expression_banks = avatar[:4]
            if len(avatar) >= 5:
                self.motion_settings = avatar[4]
        else:
            self.frame_list_cycle, self.face_list_cycle, self.coord_list_cycle = avatar[:3]
            self.expression_banks = {"neutral": (self.frame_list_cycle, self.face_list_cycle, self.coord_list_cycle)}
        self._paste_mask_cache = {}

        self.asr = MelASR(opt,self)
        self.asr.warm_up()
    
    def _get_paste_mask(self, h: int, w: int) -> np.ndarray:
        key = (h, w)
        mask = self._paste_mask_cache.get(key)
        if mask is None:
            m = np.zeros((h, w), dtype=np.float32)
            # Preserve more of the source nose and cheeks; blend the lower mouth/chin region.
            # The 256px Wav2Lip prediction is visibly softer than the 720p source when pasted over
            # a wide area, so keep the feathered mask tight around the part that actually moves.
            y1 = int(h * 0.60)
            y2 = max(y1 + 2, int(h * 0.96))
            x1 = int(w * 0.14)
            x2 = max(x1 + 2, int(w * 0.86))
            m[y1:y2, x1:x2] = 1.0
            k = max(15, (w // 8) | 1)
            m = cv2.GaussianBlur(m, (k, k), 0)
            mask = m[..., None]
            self._paste_mask_cache[key] = mask
        return mask

    def inference_batch(self, index, audiofeat_batch, expr: str = "neutral"):
        # 这里的 index 是针对当前 expression bank 的索引
        # 返回一个 batch 的推理结果，batch 大小由 self.batch_size 决定
        _, face_list, _ = self.get_expression_bank(expr)
        img_batch = []
        for i in range(self.batch_size):
            idx = self.get_frame_index(expr, index + i)
            face = face_list[idx]
            img_batch.append(face)
        img_batch, audiofeat_batch = np.asarray(img_batch), np.asarray(audiofeat_batch)

        img_masked = img_batch.copy()
        img_masked[:, face.shape[0]//2:] = 0

        img_batch = np.concatenate((img_masked, img_batch), axis=3) / 255.
        audiofeat_batch = np.reshape(audiofeat_batch, [len(audiofeat_batch), audiofeat_batch.shape[1], audiofeat_batch.shape[2], 1])
        
        img_batch = torch.FloatTensor(np.transpose(img_batch, (0, 3, 1, 2))).to(device)
        audiofeat_batch = torch.FloatTensor(np.transpose(audiofeat_batch, (0, 3, 1, 2))).to(device)

        with torch.no_grad():
            pred = self.model(audiofeat_batch, img_batch)
        pred = pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.
        return pred

    def paste_back_frame(self, pred_frame, idx: int, expr: str = "neutral"):
        frame_list, _, coord_list = self.get_expression_bank(expr)
        idx = idx % len(frame_list)
        bbox = coord_list[idx]
        combine_frame = frame_list[idx].copy()
        y1, y2, x1, x2 = bbox
        bw, bh = x2 - x1, y2 - y1
        res_frame = cv2.resize(pred_frame.astype(np.uint8), (bw, bh))
        mask = self._get_paste_mask(bh, bw)
        roi = combine_frame[y1:y2, x1:x2]
        blended = roi.astype(np.float32) * (1.0 - mask) + res_frame.astype(np.float32) * mask
        combine_frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
        return combine_frame

