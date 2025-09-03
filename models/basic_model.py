import torch
import torch.nn as nn
from .backbone import resnet18, SlotAttention, AdaSlotAttention
from models.unimodels import ImageFeatureExtractor, AudioFeatureExtractor


class AVClassifier(nn.Module):
    def __init__(self, args):
        super(AVClassifier, self).__init__()

        self.args = args
        if args.dataset == 'VGGSound':
            n_classes = 309
        elif args.dataset == 'KineticSound':
            n_classes = 31
        elif args.dataset == 'CREMAD':
            n_classes = 6
        elif args.dataset == 'AVE':
            n_classes = 28
        else:
            raise NotImplementedError('Incorrect dataset name {}'.format(args.dataset))
        self.fc_out = nn.Linear(512, n_classes)
        self.fc_out_a = nn.Linear(512, n_classes)
        self.fc_out_v = nn.Linear(512, n_classes)

        self.decoder_a = None
        self.decoder_v = None
        
        if args.method == "sga":
            # uni-modal encoder
            iename = ["ic", "is", "od"]
            self.image_extractor =  nn.ModuleList([ImageFeatureExtractor(name) for name in iename])
            for extractor in self.image_extractor:
                for name, param in extractor.named_parameters():
                    if "fc_out" not in name or "decoder" not in name:
                        param.requires_grad = False
            aename = ["ac"]
            self.audio_extractor =  nn.ModuleList([AudioFeatureExtractor(name) for name in aename])
            for extractor in self.audio_extractor:
                for param in extractor.parameters():
                    if "fc_out" not in name or "decoder" not in name:
                        param.requires_grad = False

            # slot attention
            if args.slot == "ada":
                selection = nn.Sequential(
                    nn.Linear(512, 512),
                    nn.ReLU(inplace=True),
                    nn.Linear(512, 2)
                )
                self.decoder = AdaSlotAttention(num_slots=20, dim=512, selection_network=selection, hidden_dim=512,)
                self.decoder_a = nn.ModuleList([AdaSlotAttention(num_slots=10, dim=512, selection_network=selection, hidden_dim=512,) for i in range(len(aename))])
                self.decoder_v = nn.ModuleList([AdaSlotAttention(num_slots=10, dim=512, selection_network=selection, hidden_dim=512,) for i in range(len(iename))])
            else:
                self.decoder = SlotAttention(num_slots=20, dim=512, hidden_dim=512,)
                self.decoder_a = nn.ModuleList([SlotAttention(num_slots=20, dim=512, hidden_dim=512,) for i in range(len(aename))])
                self.decoder_v = nn.ModuleList([SlotAttention(num_slots=20, dim=512, hidden_dim=512,) for i in range(len(iename))])

        self.audio_net = resnet18(modality='audio')
        self.visual_net = resnet18(modality='visual')

    def forward(self, sample, audio, visual):

        a = self.audio_net(audio)
        v = self.visual_net(visual)

        a = torch.flatten(a, 2).permute(0, 2, 1)
        v = torch.flatten(v, 2).permute(0, 2, 1)

        out = torch.cat([a, v], dim=1)
        
        if self.args.method == "sga":
            image_feats = [extractor(visual.squeeze(2)) for extractor in self.image_extractor]
            audio_feats = [extractor(sample) for extractor in self.audio_extractor]
            
            slots_m = self.decoder(out)
            slots_v = [self.decoder_v[i](image_feats[i]) for i in range(len(image_feats))]
            slots_a = [self.decoder_a[i](audio_feats[i]) for i in range(len(audio_feats))]
        
        out = out.mean(1)
        a_out = a.mean(1)
        v_out = v.mean(1)
        out = self.fc_out(out)
        a_out = self.fc_out_a(a_out)
        v_out = self.fc_out_a(v_out)

        return out, slots_m, slots_v, slots_a, a_out, v_out
