import torch

from tqdm import tqdm
import numpy as np
import sklearn.metrics
from sklearn.metrics import roc_curve
from jiwer import wer
from glob import glob
import yaml
import librosa
import os
import whisper
import pickle

def gen_speaker_embedding_ecapa(path_glob,out):
    from ecapa_utils import model_params,rawWav2KaldiFeature
    from model.ecapa_tdnn_xvector import ECAPA_TDNN
    with open("ckpt/asv/ecapa/final.params", "rb") as f:
        ecapa_state = torch.load(f, map_location=torch.device("cpu"))
    model = ECAPA_TDNN(**model_params)
    model.eval()
    model.load_state_dict(ecapa_state, strict=False)
    use_gpu=True
    if use_gpu:
        model.cuda()
    with open("ckpt/asv/ecapa/adversary_generation_enc_dec.yaml","r") as f: 
        cfg = yaml.load(f,Loader=yaml.FullLoader)
    extract_fbank = rawWav2KaldiFeature(**cfg["feature_extraction_conf"])
    data = {}
    for file_names in tqdm(path_glob,dynamic_ncols=True):
        if ".wav" in file_names or ".flac" in file_names:
            waveform_x, sr = librosa.load(file_names, sr=16000)
            with torch.no_grad():
                x = torch.tensor(waveform_x).unsqueeze(0).float()
                x_len = torch.Tensor([x.shape[-1]])
                if use_gpu:
                    x.cuda()
                    x_len.cuda()
                ori_fbank_y = extract_fbank(x,x_len)
                speaker_embedding = model(ori_fbank_y).squeeze(-1).cpu()
                file_names = os.path.basename(file_names).split(".")[0]
                data[file_names] = speaker_embedding
                # print(data)
    with open(out, 'wb') as f:
        pickle.dump(data, f)
 
def gen_speaker_embedding_resnet(path_glob,out):
    from resnet_utils import model_params,rawWav2KaldiFeature,ResNetXvector
    resnet2d = ResNetXvector(40, 7025,**model_params)
    with open("ckpt/asv/resnet/final.params", "rb") as f:
        x_vecotr = torch.load(f, map_location=torch.device("cpu"))
        # print(x_vecotr)
    resnet2d.load_state_dict(x_vecotr, strict=False)
    use_gpu = True
    if use_gpu:
        resnet2d.cuda()
    egs_conf="ckpt/asv/resnet/feat_conf.yaml"

    with open(egs_conf,'r') as fin:
        egs_params = yaml.load(fin, Loader=yaml.FullLoader)
    extract_fbank = rawWav2KaldiFeature(**egs_params)
    resnet2d.eval()
    
    data = {}
    for file_names in tqdm(path_glob):
        if ".wav" in file_names:
            waveform_x, sr = librosa.load(file_names, sr=16000)
            with torch.no_grad():
                x = torch.tensor(waveform_x).unsqueeze(0).float()
                x_len = torch.Tensor([x.shape[-1]])
                if use_gpu:
                    x.cuda()
                    x_len.cuda()
                ori_fbank_y = extract_fbank(x,x_len).squeeze(0).transpose(0,1)
                speaker_embedding = resnet2d.extract_embedding(ori_fbank_y).squeeze(-1).cpu()
                file_names = os.path.basename(file_names).split(".")[0]
                data[file_names] = speaker_embedding
    with open(out, 'wb') as f:
        pickle.dump(data, f)
               
def compute_eer(target_scores, nontarget_scores):
    y_true = np.concatenate([np.ones_like(target_scores), np.zeros_like(nontarget_scores)])
    y_scores = np.concatenate([target_scores, nontarget_scores])
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    eer_threshold_index = np.nanargmin(np.absolute(fnr - fpr))
    eer = (fpr[eer_threshold_index] + fnr[eer_threshold_index]) / 2
    # print(thresholds[eer_threshold_index])
    # print(eer)
    return eer

def cal_score_eer(trial_path, enroll_emb_path, test_emb_path):
    list = []
    # 读取trial文件路径
    for line in open(trial_path, "r"):
        arr = line.split(" ")
        list.append({'name1': arr[0], 'name2': arr[1], 'label': arr[2]})

    # 读取  speak : embedding
    with open(enroll_emb_path, "rb") as f:
        enroll_emb = pickle.load(f)

    with open(test_emb_path, "rb") as f:
        test_emb = pickle.load(f)
    scores_none = []
    scores_tar = []
    for i in list:
        # print(i['label'])
        if "nontarget" in i['label']:
            spk_emb1 = enroll_emb[i['name1']]
            spk_emb2 = test_emb[i['name2']]
            cosin_distance = torch.nn.functional.cosine_similarity(spk_emb1, spk_emb2, dim=-1)
            scores_none.append(cosin_distance.item())
            # print(1)
        else:
            spk_emb1 = enroll_emb[i['name1']]
            spk_emb2 = test_emb[i['name2']]
            cosin_distance = torch.nn.functional.cosine_similarity(spk_emb1, spk_emb2, dim=-1)
            scores_tar.append(cosin_distance.item())
            # print(2)
    # eer = compute_eer(scores_tar, scores_none)
    # print(eer)
    eer = compute_eer(scores_tar,scores_none)
    print(f"EER: {eer*100:.2f}")
    
def cal_wer(hyp_file_path, ref_file_path):
    hyps = []
    refs = []
    ref_dict = {}
    with open(ref_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) == 2:
                utt_id, text = parts
                ref_dict[utt_id] = text.upper()

    with open(hyp_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if len(parts) != 2:
                continue
            utt_id, hyp_text = parts
            hyp_text = hyp_text.upper()
            if utt_id in ref_dict:
                refs.append(ref_dict[utt_id])
                hyps.append(hyp_text)
            else:
                print(f"Warning: utt_id {utt_id} not found in reference file.", file=sys.stderr)
    total_wer = wer(refs, hyps)
    print(f"WER: {total_wer:.2%}")
    return total_wer

def transcribe_batch(gpu_id, file_paths, out_path):
    with torch.no_grad():
        model = whisper.load_model("large-v3", device=f"cuda:{gpu_id}")
        results = {}
        for wav in tqdm(file_paths, desc=f"GPU {gpu_id}"):
            result = model.transcribe(audio=wav, language="en")
            wav_name = os.path.basename(wav).split(".")[0]
            results[wav_name] = result["text"]

    def remove_punctuation(text):
        '''删除标点符号'''
        for char in text:
            if char in '.,:;?!"':
                text = text.replace(char, '')
        return text.upper()

    with open(out_path, "w", encoding="utf-8") as f:
        for key, value in results.items():
            content = remove_punctuation(value)
            f.write(key.split(".")[0] + " " + content + "\n")
    print("------------------------------")
    
if __name__ == '__main__': 
    # path = glob('/home4T_3/rwang/project/naturalspeech3_facodec/embedding-investigate/wav/libri_dev_origin/*.wav' ,recursive=True)
    path = glob('out/libri_dev/important/libri_dev_latent_zero_important_noise_45/*.wav' ,recursive=True)
    
    trial_path ="out/trials_dev"
    # EER ecapa
    gen_speaker_embedding_ecapa(path,"out/test_ecapa.pkl")
    cal_score_eer(trial_path,"out/test_ecapa.pkl","out/test_ecapa.pkl")
    
    # EER resnet
    gen_speaker_embedding_resnet(path,"out/test_resnet.pkl")
    cal_score_eer(trial_path,"out/test_resnet.pkl","out/test_resnet.pkl")
    # WER
    out_transcribe_path="out/text_transcribe"
    ref_path="out/text"
    transcribe_batch("0", path, out_transcribe_path)
    cal_wer(out_transcribe_path, ref_path)