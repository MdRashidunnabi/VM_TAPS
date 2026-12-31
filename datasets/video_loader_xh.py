from __future__ import print_function, absolute_import
import os
from PIL import Image
import numpy as np
import math
import torch
from torch.utils.data import Dataset
import random


class VideoDataset(Dataset):
    """Video Person ReID Dataset.
    Note batch data has shape (batch, seq_len, channel, height, width).
    """
    sample_methods = ['evenly', 'random', 'dense']

    def __init__(self, dataset, seq_len=15, sample='evenly', transform=None):
        self.dataset = dataset
        self.seq_len = seq_len
        self.sample = sample
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, indices):
        if isinstance(indices, (tuple, list)):
            return [self.__get_single_item__(index) for index in indices]
        return self.__get_single_item__(indices)

    def __get_single_item__(self, index):
        S = self.seq_len
        img_paths, pid, camid, trackid = self.dataset[index]
        num = len(img_paths)
        sample_clip = []
        frame_indices = list(range(num))
        if num < S:
            strip = list(range(num)) + [frame_indices[-1]] * (S - num)
            for s in range(S):
                pool = strip[s * 1:(s + 1) * 1]
                sample_clip.append(list(pool))
        else:
            inter_val = math.ceil(num / S)
            strip = list(range(num)) + [frame_indices[-1]] * (inter_val * S - num)
            for s in range(S):
                pool = strip[inter_val * s:inter_val * (s + 1)]
                sample_clip.append(list(pool))

        sample_clip = np.array(sample_clip)

        if self.sample == 'random':
            frame_indices = list(range(num))
            rand_end = max(0, len(frame_indices) - self.seq_len - 1)
            begin_index = random.randint(0, rand_end)
            end_index = min(begin_index + self.seq_len, len(frame_indices))

            indices = frame_indices[begin_index:end_index]

            for index in indices:
                if len(indices) >= self.seq_len:
                    break
                indices.append(index)
            indices = np.array(indices)
            imgseq = []
            for index in indices:
                index = int(index)
                img_path = img_paths[index]
                img = Image.open(img_path).convert('RGB')
                imgseq.append(img)

            seq = [imgseq]
            if self.transform is not None:
                seq = self.transform(seq)

            img_tensor = torch.stack(seq[0], dim=0)
            flow_tensor = None

            return img_tensor, pid, camid

        elif self.sample == 'dense':
            cur_index = 0
            frame_indices = list(range(num))
            indices_list = []
            while num-cur_index > self.seq_len:
                indices_list.append(frame_indices[cur_index:cur_index+self.seq_len])
                cur_index += self.seq_len

            last_seq = frame_indices[cur_index:]

            for index in last_seq:
                if len(last_seq) >= self.seq_len:
                    break
                last_seq.append(index)

            indices_list.append(last_seq)
            imgs_list = []
            for indices in indices_list:
                imgs = []
                for index in indices:
                    index = int(index)
                    img_path = img_paths[index]
                    img = Image.open(img_path).convert('RGB')
                    imgs.append(img)

                imgs = [imgs]
                if self.transform is not None:
                    imgs = self.transform(imgs)
                imgs = torch.stack(imgs[0], 0)
                imgs_list.append(imgs)
            imgs_tensor = torch.stack(imgs_list)
            return imgs_tensor, pid, camid, trackid, ""

        elif self.sample == 'rrs_train':
            idx = np.random.choice(sample_clip.shape[1], sample_clip.shape[0])
            number = sample_clip[np.arange(len(sample_clip)), idx]
            img_paths = np.array(list(img_paths))
            imgseq = [Image.open(img_path).convert('RGB') for img_path in img_paths[number]]

            seq = [imgseq]
            if self.transform is not None:
                seq = self.transform(seq)

            img_tensor = torch.stack(seq[0], dim=0)
            return img_tensor, pid, camid, trackid, ""

        elif self.sample == 'rrs_test':
            number = sample_clip[:, 0]
            img_paths = np.array(list(img_paths))
            imgseq = [Image.open(img_path).convert('RGB') for img_path in img_paths[number]]

            seq = [imgseq]
            if self.transform is not None:
                seq = self.transform(seq)
            img_tensor = torch.stack(seq[0], dim=0)
            return img_tensor, pid, camid, trackid, img_paths
        else:
            raise KeyError("Unknown sample method: {}. Expected one of {}".format(self.sample, self.sample_methods))
