"""
CoOp + LoRA 小样本训练器
这个文件实现了结合 CoOp (Context Optimization) 和 LoRA (Low-Rank Adaptation) 的小样本学习训练框架。
主要功能：
1. 加载预训练的 CLIP 模型
2. 应用 LoRA 适配器到模型
3. 使用 CoOp 优化上下文提示
4. 在小样本任务上进行快速适应（few-shot adaptation）
5. 评估模型性能
"""

import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.optim
import random
import os

import torch.optim

from data.datamgr import SetDataManager # use this line if aug is not used
#from data.datamgr_aug import SetDataManager # use this line if aug
from options.options_coop_lora import parse_args

from utils import *
from lora_utils import *
import torch.nn.functional as F

from datetime import datetime

from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

from loralib.utils import apply_lora, get_lora_parameters

import os

# 导入 SDR 模块
from sdr import SDRModule

#import time
#time.sleep(5400)


_tokenizer = _Tokenizer()

def load_clip_to_cpu(args):
    backbone_name = args.backbone
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    model = clip.build_model(state_dict or model.state_dict())

    return model

class TextEncoder(nn.Module):  # 文本分支
    def __init__(self, clip_model, params):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype
        #self.pos_randnlea = torch.nn.Parameter(torch.randn(self.positional_embedding.shape).cuda())
        #self.pos_rate = torch.nn.Parameter(torch.ones(1).cuda()*params.pos_rate)

        #self.alphas = torch.nn.Parameter(torch.zeros(12 - int(params.aux_param)) - 4.6) # 0.01 after softplus
        #self.alphas = torch.zeros(12 - int(params.aux_param)) + params.aux_param2


    def forward(self, prompts, tokenized_prompts, params=None):
        # print(prompts[0][0][0])
        #pos = self.pos_randnlea
        params.aux_container['txt_pos'] = self.positional_embedding.type(self.dtype).unsqueeze(0).permute(1, 0, 2)
        params.aux_container['tokenized_prompts_argmax'] = tokenized_prompts.argmax(dim=-1)
        #zero_x = torch.zeros(self.positional_embedding.type(self.dtype).shape).cuda()[5:,:]

        '''
        ratio_a = params.beta_a
        ratio_b = params.beta_b

        if self.training:
            import numpy as np
            w = np.random.beta(ratio_a, ratio_b,size=1)
            w = torch.tensor(w).cuda().float()
        else:
            w = ratio_a / (ratio_a + ratio_b)
        
        positional_embedding = w * 0.5 * (- self.positional_embedding.type(self.dtype))  + (1 - w) * 0.5 * self.positional_embedding.type(self.dtype)  
        '''
        #x = prompts + self.positional_embedding.type(self.dtype) 
    
        x = prompts +  self.positional_embedding.type(self.dtype)
        #x = prompts + torch.sigmoid(self.pos_rate) * self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        #zero_x = torch.zeros(x.shape).cuda()
        #print(zero_x.shape)
        #x = torch.cat((x[:20,:,:],zero_x[20:,:,:]),dim=0)
        #print(x.shape)
        #exit()
        x = self.transformer(x, params=params)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        
        # 保存投影前的文本特征（用于 SDR 模块）
        x_before_proj = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)]
        params.aux_container['text_features_before_proj'] = x_before_proj
        
        x = x_before_proj @ self.text_projection
        #print(torch.arange(x.shape[0]),tokenized_prompts.argmax(dim=-1))#tensor([0, 1, 2, 3, 4]) tensor([11, 12, 11,  7,  9])
        xs = []
        #x_77all = []
        
        
        
        for i in range(12):
            xs.append(self.ln_final(params.aux_container['text_block_output_%d'%i].permute(1, 0, 2)).type(self.dtype)[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection)
            #print((self.ln_final(params.aux_container['text_block_output_%d'%i].permute(1, 0, 2)).type(self.dtype) @ self.text_projection).shape)
            #x_77all.append(self.ln_final(params.aux_container['text_block_output_%d'%i].permute(1, 0, 2)).type(self.dtype) @ self.text_projection)
            
            
        params.aux_container['txt_block_feats'] = xs
        #params.aux_container['txt_block_feats'] = x_77all
        
        return x
        '''
        xs = []
        for i in range(int(params.aux_param), 12):
            xs.append(self.ln_final(params.aux_container['text_block_output_%d'%i].permute(1, 0, 2)).type(self.dtype)[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection)
        xs = torch.stack(xs) # [num_block, num_class, c]
        xs = xs.permute(1, 0, 2) # [num_class, num_block, c]
        #return xs
        xs = F.normalize(xs, dim=-1).half()
        x = xs.mean(dim=1)
        #alphas = F.softplus(self.alphas).half().cuda()
        #ws = alphas / alphas.sum()
        #x = (ws.unsqueeze(0).unsqueeze(-1).cuda() * xs).sum(0).half() # [num_class, c]
        return x
        '''
        '''
        xs = []
        for i in range(int(params.aux_param), 12):
            xs.append(self.ln_final(params.aux_container['text_block_output_%d'%i].permute(1, 0, 2)).type(self.dtype)[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection)
        xs = torch.stack(xs) # [num_block, num_class, c]
        xs = F.normalize(xs, dim=-1).half()
        if self.training:
            epsilon = 0.000001
            #self.distr = torch.distributions.dirichlet.Dirichlet(F.softplus(self.alphas.cuda()) + epsilon)
            self.distr = torch.distributions.dirichlet.Dirichlet(self.alphas.cuda())
            ws = self.distr.rsample().half().cuda()
            xs = xs + torch.randn_like(xs).cuda() * F.softplus(self.alphas.cuda()).unsqueeze(-1).unsqueeze(-1) * params.aux_param
            xs = F.normalize(xs, dim=-1).half()           
        else:
            #alphas = F.softplus(self.alphas).half().cuda()
            alphas = self.alphas
            ws = alphas / alphas.sum()
        x = (ws.unsqueeze(-1).unsqueeze(-1).cuda() * xs).sum(0).half() # [num_class, c]
        return x
        '''




class PromptLearner(nn.Module):  # prompt learner
    def __init__(self, args, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames) 
        n_ctx = args.n_ctx  # context 
        ctx_init = args.ctx_init # context initialization
        # dtype = clip_model.dtype
        dtype = torch.float16
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = args.img_size
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        if ctx_init: # 用给定的words初始化
            # use given words to initialize context vectors
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
            prompt_prefix = ctx_init

        else:  # 随机初始化
            # random initialization
            if args.csc:
                print("Initializing class-specific contexts")
                ctx_vectors = torch.empty(n_cls, n_ctx, ctx_dim, dtype=dtype)
            else:
                print("Initializing a generic context")
                ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        # print(f'Initial context: "{prompt_prefix}"')
        # print(f"Number of context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)  # to be optimized

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)
        
        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens
        self.class_token_position = args.ctp
        
    def forward(self):
        ctx = self.ctx
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix

        if self.class_token_position == "end":
            prompts = torch.cat(
                [
                    prefix,  # (n_cls, 1, dim)
                    ctx,     # (n_cls, n_ctx, dim)
                    suffix,  # (n_cls, *, dim)
                ],
                dim=1,
            )

        elif self.class_token_position == "middle":
            half_n_ctx = self.n_ctx // 2
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i_half1 = ctx[i : i + 1, :half_n_ctx, :]
                ctx_i_half2 = ctx[i : i + 1, half_n_ctx:, :]
                prompt = torch.cat(
                    [
                        prefix_i,     # (1, 1, dim)
                        ctx_i_half1,  # (1, n_ctx//2, dim)
                        class_i,      # (1, name_len, dim)
                        ctx_i_half2,  # (1, n_ctx//2, dim)
                        suffix_i,     # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        elif self.class_token_position == "front":
            prompts = []
            for i in range(self.n_cls):
                name_len = self.name_lens[i]
                prefix_i = prefix[i : i + 1, :, :]
                class_i = suffix[i : i + 1, :name_len, :]
                suffix_i = suffix[i : i + 1, name_len:, :]
                ctx_i = ctx[i : i + 1, :, :]
                prompt = torch.cat(
                    [
                        prefix_i,  # (1, 1, dim)
                        class_i,   # (1, name_len, dim)
                        ctx_i,     # (1, n_ctx, dim)
                        suffix_i,  # (1, *, dim)
                    ],
                    dim=1,
                )
                prompts.append(prompt)
            prompts = torch.cat(prompts, dim=0)

        else:
            raise ValueError
        # print(prompts.grad)
        
        return prompts

class CustomCLIP(nn.Module):  # CLIP
    def __init__(self, args, classnames, clip_model, params):
        super().__init__()
        self.prompt_learner = PromptLearner(args, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model, params)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        
        # SDR 模块初始化（条件性）
        # 只有当 args.use_sdr=True 时才初始化 SDR 模块
        self.use_sdr = getattr(args, 'use_sdr', False)
        if self.use_sdr:
            # 从 args 中获取 SDR 超参数，如果不存在则使用默认值
            lambda_orth = getattr(args, 'lambda_orth', 0.01)
            lambda_recon = getattr(args, 'lambda_recon', 0.05)
            
            # 自动检测特征维度
            # 注意：需要使用 Transformer 内部的 width，而不是最终输出的 output_dim
            # 因为层特征是在投影之前捕获的
            if hasattr(clip_model.visual, 'width'):
                hidden_dim = clip_model.visual.width
            elif hasattr(clip_model.visual, 'transformer') and hasattr(clip_model.visual.transformer, 'width'):
                hidden_dim = clip_model.visual.transformer.width
            else:
                # 默认使用 ViT-B/16 的维度
                hidden_dim = 768
                print(f"[SDR 警告] 无法自动检测特征维度，使用默认值 {hidden_dim}")
            
            # 自动检测层数
            if hasattr(clip_model.visual, 'transformer') and hasattr(clip_model.visual.transformer, 'layers'):
                num_layers = clip_model.visual.transformer.layers
            else:
                num_layers = 12
                print(f"[SDR 警告] 无法自动检测层数，使用默认值 {num_layers}")
            
            # 自动检测文本特征维度
            if hasattr(clip_model, 'transformer') and hasattr(clip_model.transformer, 'width'):
                text_dim = clip_model.transformer.width
            elif hasattr(clip_model, 'text_projection'):
                text_dim = clip_model.text_projection.shape[0]
            else:
                text_dim = 512
                print(f"[SDR 警告] 无法自动检测文本维度，使用默认值 {text_dim}")
            
            # 初始化 SDR 模块（静默模式，避免日志冗余）
            self.sdr_module = SDRModule(
                num_layers=num_layers,
                hidden_dim=hidden_dim,
                lambda_orth=lambda_orth,
                lambda_recon=lambda_recon,
                text_dim=text_dim,
                clip_visual_proj=clip_model.visual.proj if hasattr(clip_model.visual, 'proj') else None
            )
        else:
            self.sdr_module = None
        
        #ids = [0, 1]#, 10, 9, 8, 7]
        #self.cross_w = nn.Parameter(F.one_hot(torch.tensor(11), 12).to(self.dtype) + torch.randn(12).to(self.dtype) * 0.00001) # [num_block]
        #self.cross_w = nn.Parameter(torch.zeros(11).to(self.dtype)) # [num_block]
        #self.cross_w = nn.Parameter(F.one_hot(torch.tensor(ids), 12).to(self.dtype).sum(0)) # [num_block]


    def forward(self, image, label=None, params=None, sp_img=None):
        # image_features: [b, c]; text_features: [num_class, c]; label: [b]
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            # 步骤 1: 获取文本原型特征
            prompts = self.prompt_learner()        
            tokenized_prompts = self.tokenized_prompts
            text_features = self.text_encoder(prompts, tokenized_prompts, params=params) # [num_class, c]
            params.aux_container['txt_feat'] = text_features
            
            # 步骤 2: 获取视觉特征
            # 注意：image_encoder 会将 layer_features 存储到 params.aux_container['layer_features']
            image_features = self.image_encoder(image, params)
            
            # 步骤 3: SDR 处理（如果启用）
            sdr_losses = {}  # 初始化 SDR 损失字典
            
            if self.use_sdr and self.training:
                # 只在训练模式下使用 SDR
                # 获取捕获的层特征
                layer_features = params.aux_container.get('layer_features', None)
                
                if layer_features is not None and label is not None:
                    # 获取投影前的原始特征（768 维）
                    original_feature = params.aux_container.get('image_features_before_proj', image_features).clone()
                    
                    # 使用投影后的文本特征（512 维），利用 CLIP 预训练的对齐空间
                    text_prototype_512 = text_features  # [num_class, 512]
                    
                    # 调用 SDR 模块处理特征
                    # layer_features: [L, B, N, C=768]
                    # text_prototype_512: [num_class, C=512]
                    # label: [B]
                    # original_feature: [B, C=768]
                    fused_feature, sdr_losses = self.sdr_module(
                        layer_features=layer_features,
                        text_prototype=text_prototype_512,
                        labels=label,
                        original_feature=original_feature
                    )
                    
                    # SDR 输出的是 768 维特征，需要投影到 512 维
                    # 使用 image_encoder 的投影矩阵
                    if hasattr(self.image_encoder, 'proj') and self.image_encoder.proj is not None:
                        fused_feature_512 = fused_feature @ self.image_encoder.proj
                    else:
                        fused_feature_512 = fused_feature
                    
                    # 关键改进：残差结构
                    # 以原始 CLIP 特征为底色，SDR 只负责修正和去噪
                    # lambda_sdr 控制 SDR 的影响程度（默认 0.3）
                    if hasattr(params, 'lambda_sdr'):
                        lambda_sdr = params.lambda_sdr
                    else:
                        lambda_sdr = 0.3
                    image_features = image_features + lambda_sdr * fused_feature_512
                    
                    # 将 SDR 损失存储到 aux_container 供训练循环使用
                    params.aux_container['sdr_losses'] = sdr_losses
                else:
                    # 如果没有捕获到层特征或标签，记录警告
                    if layer_features is None:
                        print("[SDR 警告] 未捕获到层特征，SDR 模块未执行")
                    if label is None:
                        print("[SDR 警告] 未提供标签，SDR 模块未执行")
            
            # 处理支撑集图像（如果提供）
            if sp_img is not None:
                sp_img_feats = self.image_encoder(sp_img, params) # [B, c]
                if params.aug:
                    sp_img_feats = sp_img_feats.reshape([-1, params.test_n_way, params.n_shot, sp_img_feats.shape[-1]])
                    sp_img_feats = sp_img_feats.mean(dim=[0,2]) # [cps, c]
                else:
                    sp_img_feats = sp_img_feats.reshape([params.test_n_way, params.n_shot, sp_img_feats.shape[-1]])
                    sp_img_feats = sp_img_feats.mean(dim=1) # [cps, c]
                sp_img_feats = F.normalize(sp_img_feats, dim=-1).half()

        # 特征归一化
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        """
        if self.training:
            
            text_y_features = F.one_hot(label, text_features.shape[0]).cuda().half() @ text_features
            diff = (image_features - text_y_features).abs().detach() # [b, c]
            '''
            diff -= diff.min(1, keepdim=True)[0]
            diff /= diff.max(1, keepdim=True)[0]
            print(diff, torch.histogram(diff.float().cpu(), 10)); exit()
            image_features = image_features + torch.randn_like(image_features).cuda() * diff * 0.01
            '''
            topk_val, topk_idx = torch.topk(diff, int(params.aux_param * diff.shape[-1])) # [b, topk], [b, topk]
            topk_mask = F.one_hot(topk_idx, diff.shape[-1]).sum(dim=1).cuda() # [b, topk, c] -> [b, c]
            image_features = image_features + torch.randn_like(image_features).cuda() * topk_mask * 0.1
            
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            #text_features = text_features + torch.randn_like(text_features).cuda() * 0.1
            #text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        """

        # 计算分类 logits
        #img_tokens = image_features[:, 1:, :]; cls_tokens = image_features[:, 0, :]
        #logit_scale = self.logit_scale.exp()
        logit_scale = 4 if params.n_shot == 5 else 2

        logits = logit_scale * image_features @ text_features.t()
        '''
        cross_w = self.cross_w
        cross_w = torch.cat([self.cross_w, torch.tensor([1.]).cuda()])
        w = cross_w.abs() / cross_w.abs().sum() # [num_block]
        all_logits = logit_scale * image_features.unsqueeze(0) @ text_features.permute(1, 2, 0) # [num_block, b, num_class]
        logits = (all_logits * w.unsqueeze(-1).unsqueeze(-1)).sum(0)
        '''

        if sp_img is not None:
            logits = logits + params.aux_param * image_features @ sp_img_feats.t() * logit_scale
        '''
        if self.training:
            txt_tokens = params.aux_container['visual_feat_map'][:, -text_features.shape[0]:, :] # [b, cps, c]
            print(torch.norm(txt_tokens, dim=-1)); exit()
            txt_tokens = F.normalize(txt_tokens, dim=-1)
            token_logits = image_features.unsqueeze(1) @ txt_tokens.permute(0, 2, 1) # [b, 1, cps]
            token_logits = token_logits.squeeze() * logit_scale
            params.aux_container['token_logits'] = token_logits       
            return token_logits
        '''
        return logits



def log(out, log_str):
    out.write(log_str + '\n')
    out.flush()
    print(log_str)


def finetune(args, dataset):
    # --- 1. 初始化日志系统 ---
    current_time = datetime.now()
    time_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
    out_file = 'output/log/'+dataset + '/coop_lora/'
    if os.path.exists(out_file):
        out_file = out_file + time_str+'.txt'
        out = open(out_file, 'a')
    else:
        os.makedirs('output/log/'+dataset + '/coop_lora')
        out_file = out_file + time_str+'.txt'
        out = open(out_file, 'a')

    # --- 2. 设定小样本参数 ---
    n_way = args.test_n_way # 类别数 (例如 5 类)
    n_support = args.n_shot # 支撑集样本数 (例如 5 张/类)
    n_query = 15 # 查询集样本数 (测试集，通常每类 15 张)

    total_num = 0
    # 根据 shot 数决定测试的回合数 (800 或 400)
    iter_num = 800 if args.n_shot == 1 else 400
    acc_all = [] # 存储每个 episode 的准确率

    # --- 3. 配置数据加载器 (DataLoader) ---
    image_size = 224
    split = args.split
    loadfile = os.path.join(args.data_path, dataset, split + '.json')
    # datamgr 负责根据 Few-shot 规则对数据进行采样
    datamgr = SetDataManager(image_size, n_way, n_support, n_query, n_eposide = iter_num)
    data_loader = datamgr.get_data_loader(loadfile, aug = args.aug)
    
    # --- 4. 类别标签硬编码 (针对不同数据集) ---
    if dataset == "CropDiseases":
        
        label_names=["Apple___Apple_scab",
                    "Apple___Black_rot",
                    "Apple___Cedar_apple_rust",
                    "Apple___healthy",
                    "Blueberry___healthy",
                    "Cherry_(including_sour)___Powdery_mildew",
                    "Cherry_(including_sour)___healthy",
                    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
                    "Corn_(maize)___Common_rust_",
                    "Corn_(maize)___Northern_Leaf_Blight",
                    "Corn_(maize)___healthy",
                    "Grape___Black_rot",
                    "Grape___Esca_(Black_Measles)",
                    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
                    "Grape___healthy",
                    "Orange___Haunglongbing_(Citrus_greening)",
                    "Peach___Bacterial_spot",
                    "Peach___healthy",
                    "Pepper,_bell___Bacterial_spot",
                    "Pepper,_bell___healthy",
                    "Potato___Early_blight",
                    "Potato___Late_blight",
                    "Potato___healthy",
                    "Raspberry___healthy",
                    "Soybean___healthy",
                    "Squash___Powdery_mildew",
                    "Strawberry___Leaf_scorch",
                    "Strawberry___healthy",
                    "Tomato___Bacterial_spot",
                    "Tomato___Early_blight",
                    "Tomato___Late_blight",
                    "Tomato___Leaf_Mold",
                    "Tomato___Septoria_leaf_spot",
                    "Tomato___Spider_mites Two-spotted_spider_mite",
                    "Tomato___Target_Spot",
                    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
                    "Tomato___Tomato_mosaic_virus",
                    "Tomato___healthy"]
    elif dataset == "EuroSAT":
        label_names=["Annual Crop Land",
                    "Forest",
                    "Herbaceous Vegetation Land",
                    "Highway or Road",
                    "Industrial Buildings",
                    "Pasture Land",
                    "Permanent Crop Land",
                    "Residential Buildings",
                    "River",
                    "Sea or Lake",]
    elif dataset == "ISIC2018":
        label_names=["Melanoma",
                     "Melanocytic Nevus",
                     "Basal Cell Carcinoma",
                     "Actinic Keratosis",
                     "Benign Keratosis",
                     "Dermatofibroma",
                     "Vascular Lesion"]
    elif dataset == "ISIC":
        label_names=["Melanoma",
                     "Melanocytic Nevus",
                     "Basal Cell Carcinoma",
                     "Actinic Keratosis",
                     "Benign Keratosis",
                     "Dermatofibroma",
                     "Vascular Lesion"]
    elif dataset == "ChestX":
        label_names=["Atelectasis",
                     "Cardiomegaly",
                     "Effusion",
                     "Infiltration",
                     "Mass",
                     "Nodule",
                     "Pneumothorax"]

    # classname_file = args.data_path + "/" + dataset + "/classname.txt"
    # label_names = []
    # for name in open(classname_file):
    #     label_names.append(name)

    # --- 5. 核心：进入 Episode 任务大循环 ---
    # 每一轮 (x, y) 都是一个新的 Few-shot 任务
    
    # 如果启用了 SDR，设置特征捕获标志
    if args.use_sdr:
        params.capture_features = True
    
    for i, (x, y) in enumerate(data_loader):
        # x 形状: [5, 20, 3, 224, 224] (5类，每类 5支持+15查询=20张)

        ### no aug: x: [cps, spc + qpc, 3, 224, 224]; y: [cps, spc + qpc]
        ### aug: x: list of [cps, spc + qpc, 3, 224, 224], list len = 5; y: list of [cps, spc + qpc], list len = 5
        ### aug list: first element refers to no aug, each row in y is the same
        
        # 提取当前任务选中的类别索引
        if params.aug:
            idxs = [row[0].item() for row in y[0]]
        else:
            idxs = [row[0].item() for row in y]# 从 Tensor 中提取原始 int
        batch_classnames = [label_names[idx] for idx in idxs]
        
         # --- 6. 模型重置 (每一轮都从头开始) ---
        clip_model = load_clip_to_cpu(args) # 加载预训练 CLIP 权重
        list_lora_layers = apply_lora(args, clip_model) # 动态给视觉层注入 LoRA 矩阵
        coop_lora_model = CustomCLIP(args, batch_classnames, clip_model, params) # 组装 PromptLearner
        
        # 在第一个 episode 时记录 SDR 状态（简化版）
        if i == 0:
            if hasattr(coop_lora_model, 'use_sdr') and coop_lora_model.use_sdr:
                log(out, "=" * 60)
                log(out, f"[SDR] λ_orth={args.lambda_orth}, λ_recon={args.lambda_recon}")
                log(out, "=" * 60)
            else:
                log(out, "=" * 60)
                log(out, "[SDR] 未启用")
                log(out, "=" * 60)
        
        # 加载源域预训练好的权重 (如果提供路径的话)
        if params.ckp_path is not None:
            pre_model_state_dict = torch.load(params.ckp_path)
            model_state_dict = coop_lora_model.state_dict()
            number = 0
            # 过滤掉不匹配的权重名
            for name in pre_model_state_dict['state'].keys():
                if name in model_state_dict.keys() and "prompt_learner.token_" not in name:# and "lora" not in name:
                    number += 1
                    model_state_dict[name] = pre_model_state_dict['state'][name]
            coop_lora_model.load_state_dict(model_state_dict)

        # 将参数转换为 FP16 (半精度) 以节省显存
        for name, param in coop_lora_model.named_parameters():
            # param = param.to(torch.float32)
            param = param.type(torch.float16)

        # --- 7. 参数冻结 (Freeze) ---
        for name, param in coop_lora_model.named_parameters():
            # 只有 prompt_learner、lora 层和 sdr_module 的 requires_grad 被设为 True
            # 添加 "sdr_module" 到可训练参数列表中
            if "prompt_learner" not in name and "lora" not in name and "sdr_module" not in name and "txt_w" not in name and "vpt" not in name and 'txt2visual_proj' not in name and 'ln_1_pos' not in name and 'pos_rate' not in name :
                #print('nograd:',name)
                param.requires_grad_(False) # 锁死其余参数，不参与优化
            #else:
                #print('grad:',name)
       #exit()
        total_epoch = args.total_epoch
        batch_size = 9999 # use all support samples in each step

        # --- 8. 定义优化器（支持 SDR 差异化学习率）---
        lora_params = get_lora_parameters(coop_lora_model)
        coop_params = []
        sdr_afw_params = []      # AFW alpha 参数（需要较高学习率）
        sdr_proj_params = []     # visual_to_text 投影层（需要较低学习率）
        sdr_osd_params = []      # OSD 投影矩阵（需要极低学习率）
        other_params = []
        
        for name, param in coop_lora_model.named_parameters():
            if not param.requires_grad:
                continue
                
            if "prompt_learner" in name:
                coop_params.append(param)
            elif "lora" in name:
                # LoRA 参数已经在 lora_params 中
                pass
            elif "sdr_module" in name:
                # SDR 模块的参数需要差异化学习率
                if "afw.alpha" in name:
                    sdr_afw_params.append(param)
                elif "visual_to_text" in name:
                    sdr_proj_params.append(param)
                elif "osd.down_projections" in name or "osd.up_projections" in name or "osd.alphas" in name:
                    # 🔧 抢救操作 1: 修复 OSD 参数收集（Rank-8 版本使用 down/up_projections）
                    sdr_osd_params.append(param)
                else:
                    other_params.append(param)
            else:
                other_params.append(param)
        
        # 创建优化器
        lora_optimizer = torch.optim.AdamW(
            lora_params, lr=args.lora_lr
        )
        coop_optimizer = torch.optim.SGD(
            coop_params, lr=args.coop_lr, momentum=0.9, weight_decay=5e-4
        )
        
        # 🔧 抢救操作 2-5: 激进优化策略
        # 2. 移除过强约束：lambda_recon 降至 0.05（最大化释放分类梯度）
        # 3. 学习率暴增：OSD 学习率提升至 1e-2（Jumpstart，强制激活）
        # 4. 增大扰动：初始化扰动已在 osd.py 中提升至 0.05
        # 6. 抑制过拟合：OSD 增加 0.01 权重衰减（loss_cls=0.05 太低，模型钻牛角尖）
        if args.use_sdr and (sdr_afw_params or sdr_proj_params or sdr_osd_params):
            sdr_param_groups = []
            if sdr_afw_params:
                sdr_param_groups.append({'params': sdr_afw_params, 'lr': 5e-3, 'weight_decay': 5e-4})  # AFW: 适中学习率
            if sdr_proj_params:
                sdr_param_groups.append({'params': sdr_proj_params, 'lr': 1e-6, 'weight_decay': 5e-4})  # 投影层: 极低学习率（仅微调）
            if sdr_osd_params:
                # 🔧 抢救操作 3: 学习率暴增至 1e-2（Jumpstart）
                # 🔧 抢救操作 6: 权重衰减 0.01（抑制过拟合，防止在 5-shot 上钻牛角尖）
                # 目的：强制激活 OSD 学习，观察 loss_orth 是否剧烈波动
                # 如果依然不动，说明梯度传播路径有断点
                sdr_param_groups.append({'params': sdr_osd_params, 'lr': 1e-2, 'weight_decay': 0.01})
            
            sdr_optimizer = torch.optim.SGD(
                sdr_param_groups, momentum=0.9
            )
            print(f"[SDR 优化器 - 抢救模式] AFW: 5e-3, visual_to_text: 1e-6, OSD: 1e-2（Jumpstart + WD=0.01）")
            print(f"[SDR 优化器] 已收集 OSD 参数: {len(sdr_osd_params)} 个")
        else:
            sdr_optimizer = None
        
        # 其他参数
        if other_params:
            other_optimizer = torch.optim.SGD(
                other_params, lr=args.base_lr, momentum=0.9, weight_decay=5e-4
            )
        else:
            other_optimizer = None
    
        coop_lora_model = coop_lora_model.cuda() # 整体搬运到显存

        # --- 9. 数据准备：切分 Support 和 Query ---
        if params.aug:
            n_query = x[0].size(1) - n_support
            multi_x = x
            sup_x = []; qry_x = []; label = []
            for x in multi_x:
                x = x.cuda()
                x_var = Variable(x)

                support_size = n_way * n_support 
               
                # [0,0,0,0,0,1,1,1,1,1,2,2,2,2,2,3,3,3,3,3,4,4,4,4,4]
                y_a_i = Variable(torch.from_numpy(np.repeat(range(n_way), n_support))).cuda() 
                x_b_i = x_var[:, n_support:,:,:,:].contiguous().view(n_way* n_query, *x.size()[2:]) 
                x_a_i = x_var[:,:n_support,:,:,:].contiguous().view(n_way* n_support, *x.size()[2:]) # (25, 3, 224, 224)

                sup_x.append(x_a_i); qry_x.append(x_b_i); label.append(y_a_i)

            x_a_i = torch.cat(sup_x, dim=0) # [num_aug * cps * spc, c, h, w]
            y_a_i = torch.cat(label, dim=0) # [num_aug * cps * spc]
            #x_a_i = sup_x[1] # [cps * spc, c, h, w]
            #y_a_i = label[1] # [cps * spc]

            x_b_i = qry_x[0] # [cps * qpc, c, h, w], only use the no-aug version
           
        else:
            n_query = x.size(1) - n_support
            x = x.cuda()
            x_var = Variable(x)

            support_size = n_way * n_support 
           
            # [0,0,0,0,0,1,1,1,1,1,2,2,2,2,2,3,3,3,3,3,4,4,4,4,4]
            y_a_i = Variable(torch.from_numpy(np.repeat(range(n_way), n_support))).cuda() 
            x_b_i = x_var[:, n_support:,:,:,:].contiguous().view(n_way* n_query, *x.size()[2:]) 
            x_a_i = x_var[:,:n_support,:,:,:].contiguous().view(n_way* n_support, *x.size()[2:]) # (25, 3, 224, 224)

        support_size = x_a_i.shape[0]
        
        # --- 10. 内循环：100 轮突击复习 (Fine-tuning) ---
        epoch_loss = []
        coop_lora_model.train() # 切换到训练模式（启用 Dropout/BatchNorm 等）
        for epoch in range(total_epoch):
            # 🔧 核心修复 13: Orth-Warmup 策略（动态调整正交权重）
            if hasattr(coop_lora_model, 'use_sdr') and coop_lora_model.use_sdr:
                coop_lora_model.sdr_module.update_orth_weight(epoch, total_epoch)
                # 每 20 个 epoch 记录一次权重变化
                if epoch % 20 == 0 and epoch > 0:
                    current_lambda = coop_lora_model.sdr_module.lambda_orth
                    log(out, f"[SDR Orth-Warmup] Epoch {epoch}: lambda_orth = {current_lambda:.6f}")
            
            rand_id = np.random.permutation(support_size)
            
            for j in range(0, support_size, batch_size):
                # 零梯度重置
                coop_optimizer.zero_grad()
                lora_optimizer.zero_grad()
                if sdr_optimizer is not None:
                    sdr_optimizer.zero_grad()
                if other_optimizer is not None:
                    other_optimizer.zero_grad()
                
                # 前向传播：计算 Support 集的得分 (Logits)
                selected_id = torch.from_numpy(rand_id[j: min(j+batch_size, support_size)]).cuda()
                
                z_batch = x_a_i[selected_id]
                y_batch = y_a_i[selected_id]  # support label
                params.aux_container['label'] = y_batch
                #print(y_batch.shape)
                #exit()

                # logits = forward(args, model, batch_classnames, z_batch)
                logits = coop_lora_model(z_batch, label=y_batch, params=params)#, sp_img=x_a_i)

                # 计算交叉熵损失（分类损失）
                loss_cls = F.cross_entropy(logits, y_batch)
                
                # 初始化总损失为分类损失
                loss = loss_cls
                
                # 如果启用了 SDR，添加 SDR 相关损失
                if hasattr(coop_lora_model, 'use_sdr') and coop_lora_model.use_sdr:
                    sdr_losses = params.aux_container.get('sdr_losses', {})
                    if sdr_losses:
                        # 添加 SDR 损失（包括正交损失和重构损失）
                        loss_sdr = sdr_losses.get('loss_sdr', torch.tensor(0.0).cuda())
                        loss_orth = sdr_losses.get('loss_orth', torch.tensor(0.0).cuda())
                        loss_recon = sdr_losses.get('loss_recon', torch.tensor(0.0).cuda())
                        loss = loss_cls + loss_sdr
                        
                        # 每 20 个 epoch 记录一次 SDR 损失详情（避免日志过多）
                        if epoch % 20 == 0 and j == 0:
                            diagnostics = sdr_losses.get('diagnostics', {})
                            loss_recon_512 = sdr_losses.get('loss_recon_512', torch.tensor(0.0))
                            loss_recon_768 = sdr_losses.get('loss_recon_768', torch.tensor(0.0))
                            
                            log_str = f"[SDR] Epoch {epoch}: loss_cls={loss_cls.item():.4f}, loss_orth={loss_orth.item():.4f}, loss_recon={loss_recon.item():.4f}"
                            log_str += f" (512D={loss_recon_512.item():.4f}, 768D={loss_recon_768.item():.4f})"
                            if diagnostics:
                                log_str += f", feat_diff={diagnostics.get('feature_diff', 0):.4f}, score_mean={diagnostics.get('score_mean', 0):.4f}"
                            
                            # 🔧 优化 3: 监控动态残差系数 (Learnable Alpha)
                            # 打印 OSD 模块的 alpha 均值，检查梯度是否传回
                            if hasattr(coop_lora_model.sdr_module, 'osd') and hasattr(coop_lora_model.sdr_module.osd, 'alphas'):
                                alpha_mean = coop_lora_model.sdr_module.osd.alphas.mean().item()
                                alpha_std = coop_lora_model.sdr_module.osd.alphas.std().item()
                                alpha_min = coop_lora_model.sdr_module.osd.alphas.min().item()
                                alpha_max = coop_lora_model.sdr_module.osd.alphas.max().item()
                                log_str += f", alpha_mean={alpha_mean:.4f}±{alpha_std:.4f} (min={alpha_min:.4f}, max={alpha_max:.4f})"
                            
                            log(out, log_str)
                            
                
                # print(loss)

                #token_logits = params.aux_container['token_logits']
                #token_loss = F.cross_entropy(token_logits, y_batch)
                #loss = loss + token_loss * params.aux_param2

                epoch_loss.append(loss.cpu().detach().numpy())

                # 反向传播：计算链式法则求导后的梯度
                loss.backward()
                #print(coop_lora_model.text_encoder.alphas.grad); exit()

                # 更新权重: W = W - lr * grad
                coop_optimizer.step()
                lora_optimizer.step()
                if sdr_optimizer is not None:
                    sdr_optimizer.step()
                if other_optimizer is not None:
                    other_optimizer.step()

        # --- 11. 评估：正式考试 ---
        # if args.save_lora:
        #     save_lora(args, list_lora_layers)
        coop_lora_model.eval()
        
        # 如果启用了 SDR，记录 AFW 权重分布（每 50 个 episode 记录一次，避免日志过多）
        if hasattr(coop_lora_model, 'use_sdr') and coop_lora_model.use_sdr :
            # 获取 AFW 的层权重
            weights = F.softmax(coop_lora_model.sdr_module.afw.alpha / coop_lora_model.sdr_module.afw.temperature, dim=0).detach().cpu().numpy()
            # 找出权重最大的 3 层和最小的 1 层
            top3_idx = weights.argsort()[-3:][::-1]
            min_idx = weights.argmin()
            weights_str = ", ".join([f"L{idx}:{weights[idx]:.3f}" for idx in top3_idx])
            log_str = f"[SDR-AFW] Episode {i}: Top-3 层权重 = {weights_str}, Min = L{min_idx}:{weights[min_idx]:.3f}, Max/Min Ratio = {weights.max()/weights.min():.2f}"
            log(out, log_str)

        # [0,0,0,....,1,1,1,......4,4,4,...]
        y_query = np.repeat(range(n_way), n_query)
        params.aux_container['label'] = torch.tensor(y_query).cuda()

        #print(F.softplus(coop_lora_model.text_encoder.alphas) / F.softplus(coop_lora_model.text_encoder.alphas).sum()); exit()
       
        output = coop_lora_model(x_b_i.cuda(), params=params)#, sp_img=x_a_i.cuda())

        # output = evaluate(args, model, batch_classnames, x_b_i.cuda())
        topk_scores, topk_labels = output.data.topk(1, 1, True, True)
        topk_ind = topk_labels.cpu().numpy()
        
        top1_correct = np.sum(topk_ind[:,0] == y_query)
        correct_this, count_this = float(top1_correct), len(y_query)
        acc_all.append((correct_this/ count_this *100))
        
        acc_all_np = np.asarray(acc_all); acc_mean = np.mean(acc_all_np); acc_std = np.std(acc_all_np)
        log_str = dataset + ' iteration %d/%d : Query Acc = %4.2f, Avg Acc = %4.2f%% +- %4.2f%%'%(i, iter_num, correct_this/ count_this *100, acc_mean, 1.96 * acc_std/np.sqrt(total_num+1))
        log(out, log_str)
        
        # 每个 iteration 之间添加分割线（提高可读性）
        if (i + 1) % 1 == 0:  # 每个 iteration 后都添加
            log(out, "-" * 60)
        '''
        for ii in range(12):
            print(np.mean(params.aux_container['values_%d'%ii]))
        print('*'*40)
        '''
        
        if total_num % 100 == 0:
            acc_all_np = np.asarray(acc_all)
            acc_mean = np.mean(acc_all_np)
            acc_std = np.std(acc_all_np)
            #print(dataset, '|', total_num, '/', iter_num, ' Acc = %4.2f%% +- %4.2f%%' %(acc_mean, 1.96 * acc_std/np.sqrt(total_num+1)))
            print_str = str(dataset) + ' | ' + str(total_num) +  ' / ' + str(iter_num) + ' Acc = %4.2f%% +- %4.2f%%'%(acc_mean, 1.96 * acc_std/np.sqrt(total_num+1)); log(out, print_str)

        total_num = total_num + 1
        ####################

    acc_all = np.asarray(acc_all)
    acc_mean = np.mean(acc_all)
    acc_std = np.std(acc_all)
    log_str = dataset[:4] + ' %d Test Acc = %4.2f%% +- %4.2f%%' %(iter_num,  acc_mean, 1.96* acc_std/np.sqrt(iter_num))
    log(out, log_str)

# --- main ---
if __name__ == '__main__':

    # parse argument
    params = parse_args('test')
    
    seed = params.seed
    print("set seed = %d" % seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print('FineTune! {} shots on {} dataset'.format(params.n_shot, params.dataset))
    remove_featurefile = True

    if(params.dataset == 'multi'):
        # 当前数据集可用
        all_dataset = ['ChestX','ISIC2018']
        # all_dataset = ['CropDiseases', 'EuroSAT', 'ISIC2018', 'ChestX']
        #, 'cub', 'cars', 'places', 'plantae']
        # all_dataset = ['cub', 'cars', 'places', 'plantae']
        for test_dataset in all_dataset:
            # 检查数据集文件是否存在
            split_file = os.path.join(params.data_path, test_dataset, params.split + '.json')
            if os.path.exists(split_file):
                print(f"Processing dataset: {test_dataset}")
                params.dataset = test_dataset
                acc = finetune(params, test_dataset)
            else:
                print(f"Warning: Dataset file {split_file} not found, skipping {test_dataset}")

    else:
        # 检查单个数据集文件是否存在
        split_file = os.path.join(params.data_path, params.dataset, params.split + '.json')
        if os.path.exists(split_file):
            acc = finetune(params, params.dataset)
        else:
            print(f"Error: Dataset file {split_file} not found!")
            print(f"Available datasets: Check if dataset directory exists in {params.data_path}/")
            print(f"Currently available datasets may include: ISIC2018, EuroSAT (if downloaded)")
            # 尝试查找可用的数据集
            import glob
            available_datasets = []
            for d in os.listdir(params.data_path):
                if os.path.isdir(os.path.join(params.data_path, d)):
                    if os.path.exists(os.path.join(params.data_path, d, params.split + '.json')):
                        available_datasets.append(d)
            if available_datasets:
                print(f"Found available datasets with {params.split}.json: {available_datasets}")
                print("Please specify one of these datasets using -dataset option")
            else:
                print(f"No datasets found with {params.split}.json in {params.data_path}/")
