import torch
import torchaudio.compliance.kaldi as kaldi

import sys
sys.path.insert(0, 'asv-subtools/pytorch')

from libs.egs.kaldi_features import InputSequenceNormalization
from libs.support.utils import batch_pad_right,get_torchaudio_backend

model_params = {
    "inputs_dim": 40,
    "num_targets": 7205,
    "aug_dropout": 0., "tail_dropout": 0.,
    "training": False, "extracted_embedding": "near",
    "ecapa_params": {"channels": 1024,
                     "embd_dim": 192,
                     "mfa_conv": 1536,
                     "bn_params": {"momentum": 0.5, "affine": True, "track_running_stats": True}},

    # statistics, lde, attentive, multi-head, multi-resolution
    "pooling": "ecpa-attentive",
    "pooling_params": {
        "hidden_size": 128,
        "time_attention": True,
        "stddev": True,
    },
    "fc1": False,
    "fc1_params": {
        "nonlinearity": 'relu', "nonlinearity_params": {"inplace": True},
        "bn-relu": False,
        "bn": True,
        "bn_params": {"momentum": 0.5, "affine": False, "track_running_stats": True}},

    "fc2_params": {
        "nonlinearity": '', "nonlinearity_params": {"inplace": True},
        "bn-relu": False,
        "bn": True,
        "bn_params": {"momentum": 0.5, "affine": False, "track_running_stats": True}},

    "margin_loss": True,
    "margin_loss_params": {
        "method": "aam", "m": 0.2, "feature_normalize": True,
        "s": 30, "mhe_loss": False, "mhe_w": 0.01},

    "use_step": False,
    "step_params": {
        "margin_warm":False,
        "margin_warm_conf":{"start_epoch":1,"end_epoch":1,"offset_margin":-0.0,"init_lambda":1.0},
        "T": None,
        "m": True, "lambda_0": 0, "lambda_b": 1000, "alpha": 5, "gamma": 1e-4,
        "s": False, "s_tuple": (30, 12), "s_list": None,
        "t": False, "t_tuple": (0.5, 1.2),
        "p": False, "p_tuple": (0.5, 0.1)}
}

class rawWav2KaldiFeature(object):
    """ This class extract features as kaldi's compute-mfcc-feats.

    Arguments
    ---------
    feat_type: str (fbank or mfcc).
    feature_extraction_conf: dict
        The config according to the kaldi's feature config.
    """

    def __init__(self,feature_type='fbank',kaldi_featset={},mean_var_conf={}):
        super().__init__()
        assert feature_type in ['mfcc','fbank']
        self.feat_type=feature_type
        self.kaldi_featset=kaldi_featset
        if self.feat_type=='mfcc':
            self.extract=kaldi.mfcc
        else:
            self.extract=kaldi.fbank
        if mean_var_conf is not None:
            self.mean_var=InputSequenceNormalization(**mean_var_conf)
        else:
            self.mean_var=torch.nn.Identity()

    def __call__(self,wav,wav_len,sample_rate=16000):
        """ make features.
            wav : B x T
            wav_len : B
        """


        self.kaldi_featset['sample_frequency'] = sample_rate
        lens = wav_len
        waveforms = wav * (1 << 15)
        feats = []
        labels=[]
        keys=[]
        feature_len=[]
        # lens=lens*waveforms.shape[-1]
        # print(lens)
        for i,waveform in enumerate(waveforms):
            # print(waveform.shape)
            if len(waveform.shape)==1:
                # add channel
                waveform=waveform.unsqueeze(0)
            else:
                waveform = waveform.transpose(0, 1)

            waveform= waveform[:,:lens[i].long()]
            # print(wav.shape)
            # print(waveform.shape,print(lens[i]))
            feat=self.extract(waveform,**self.kaldi_featset)
            # print(feat)
            # if(torch.any((torch.isnan(feat)))):
            #     logging.warning('Failed to make featrue for {}, aug version:{}')
            #     continue
            feat=self.mean_var(feat)
            feat=feat.transpose(-1,-2)
            # print(feat.shape)
            feats.append(feat)
            feature_len.append(feat.shape[0])
            # labels.append(label[i])
            # keys.append(key)
        # feats=torch.cat([feat.unsqueeze(0) for feat in feats],dim=0)
        feats,_=batch_pad_right(feats)
        # max_len = max([feat.size(0) for feat in feats])
        return feats


