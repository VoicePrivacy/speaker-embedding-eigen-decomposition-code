from glob import glob
import os
import pickle
import random
import sys
import librosa
import torch
import soundfile as sf
from tqdm import tqdm

sys.path.insert(0, "naturalspeech3_facodec")
from ns3_codec import FACodecEncoderV2, FACodecDecoderV2
from huggingface_hub import hf_hub_download
import numpy as np


fa_encoder_v2 = FACodecEncoderV2(
    ngf=32,
    up_ratios=[2, 4, 5, 5],
    out_channels=256,
)

fa_decoder_v2 = FACodecDecoderV2(
    in_channels=256,
    upsample_initial_channel=1024,
    ngf=32,
    up_ratios=[5, 5, 4, 2],
    vq_num_q_c=2,
    vq_num_q_p=1,
    vq_num_q_r=3,
    vq_dim=256,
    codebook_dim=8,
    codebook_size_prosody=10,
    codebook_size_content=10,
    codebook_size_residual=10,
    use_gr_x_timbre=True,
    use_gr_residual_f0=True,
    use_gr_residual_phone=True,
)

encoder_v2_ckpt = "ckpt/ns3_facodec_encoder_v2.bin"
decoder_v2_ckpt = "ckpt/ns3_facodec_decoder_v2.bin"
torch.cuda.set_device(0)

fa_encoder_v2.load_state_dict(torch.load(encoder_v2_ckpt))
fa_decoder_v2.load_state_dict(torch.load(decoder_v2_ckpt))

fa_encoder_v2.cuda()
fa_decoder_v2.cuda()

def load_audio(wav_path):
    wav = librosa.load(wav_path, sr=16000)[0]
    wav = torch.from_numpy(wav).float().cuda()
    wav = wav.unsqueeze(0).unsqueeze(0)
    return wav

# /home4T_3/rwang/project/naturalspeech3_facodec/embedding-investigate/emb/train_clean_360_origin.pkl
# with open(
#     "/home4T_3/rwang/project/naturalspeech3_facodec/embedding-investigate/emb/libri_dev_origin.pkl",
#     "rb",
# ) as f:
#     reference_emb = pickle.load(f)


# cov = torch.cov(emb.T)
# # cov = np.cov(emb.numpy(),rowvar = False)
# eigenvalues, eigenvectors = np.linalg.eig(cov)
# sorted_indices = np.argsort(eigenvalues)[::-1]  #
# sorted_eigenvalues = eigenvalues[sorted_indices]
# sorted_eigenvectors = eigenvectors[:, sorted_indices]

eigenvectors = torch.load(
    "ckpt/eigenvectors.pt"
).cuda()


def gen_noise_embedding(spk_embs_a, type, intensity):
    spk_embs_a=spk_embs_a.squeeze(0)
    if "regen" in type:
        emb = spk_embs_a
    if "latent_zero_important" in type:
        x = torch.linalg.solve(eigenvectors,spk_embs_a)
        x[:intensity] = 0
        emb = torch.mm(eigenvectors, x.unsqueeze(1)).squeeze(1)
    if "latent_zero_unimportant" in type:
        x = torch.linalg.solve(eigenvectors, spk_embs_a)
        x[-intensity:] = 0
        emb = torch.mm(eigenvectors, x.unsqueeze(1)).squeeze(1)
    if "latent_zero_middle_200" in type:
        x = torch.linalg.solve(eigenvectors, spk_embs_a)
        x[200 - intensity : 200] = 0
        emb = torch.mm(eigenvectors, x.unsqueeze(1)).squeeze(1)
    return emb


def vc_noise(source, out, type, intensity):
    with torch.no_grad():
        wav_a = load_audio(source)
        enc_out_a = fa_encoder_v2(wav_a)
        prosody_a = fa_encoder_v2.get_prosody_feature(wav_a)
        vq_post_emb_a, vq_id_a, _, quantized, spk_embs_a = fa_decoder_v2(
            enc_out_a, prosody_a, eval_vq=False, vq=True
        )
        vq_post_emb_a_to_b = fa_decoder_v2.vq2emb(vq_id_a, use_residual=False)
        spk_embs_b = gen_noise_embedding(spk_embs_a, type, intensity).unsqueeze(0)
        recon_wav_a_to_b = fa_decoder_v2.inference(vq_post_emb_a_to_b, spk_embs_b)
        sf.write(out, recon_wav_a_to_b[0][0].cpu().numpy(), 16000)

if __name__ == "__main__":

    input_file_paths = glob(
        "/home4T_3/rwang/project/naturalspeech3_facodec/embedding-investigate/wav/libri_dev_origin/*.wav"
    )

    type = "latent_zero_middle_200"
    # intensitys = [65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120]
    intensitys = [45]
    for intensity in intensitys:
        name = "libri_dev_{}_noise_{}".format(type, intensity)
        # input_file_paths = glob('/home4T_3/rwang/project/naturalspeech3_facodec/embedding-investigate/wav/{}/*.wav'.format(name) ,recursive=True)
        out = f"out/libri_dev/middle/{name}"
        os.makedirs(out, exist_ok=True)
        for input_path in tqdm(input_file_paths,dynamic_ncols=True):
            out_path = os.path.join(out, os.path.basename(input_path))
            vc_noise(input_path, out_path, type, intensity)

    type = "latent_zero_important"
    # intensitys = [65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120]
    intensitys = [45]
    for intensity in intensitys:
        name = "libri_dev_{}_noise_{}".format(type, intensity)
        # input_file_paths = glob('/home4T_3/rwang/project/naturalspeech3_facodec/embedding-investigate/wav/{}/*.wav'.format(name) ,recursive=True)
        out = f"out/libri_dev/important/{name}"
        os.makedirs(out, exist_ok=True)
        for input_path in tqdm(input_file_paths,dynamic_ncols=True):
            out_path = os.path.join(out, os.path.basename(input_path))
            vc_noise(input_path, out_path, type, intensity)

    type = "latent_zero_unimportant"
    intensitys = [15]
    for intensity in intensitys:
        name = "libri_dev_{}_noise_{}".format(type, intensity)
        # print(name)
        # input_file_paths = glob('/home4T_3/rwang/project/naturalspeech3_facodec/embedding-investigate/wav/{}/*.wav'.format(name) ,recursive=True)
        out = "out/libri_dev/unimportant/{}".format(
            name
        )
        os.makedirs(out, exist_ok=True)
        for input_path in tqdm(input_file_paths):
            out_path = os.path.join(out, os.path.basename(input_path))
            vc_noise(input_path, out_path, type, intensity)

 