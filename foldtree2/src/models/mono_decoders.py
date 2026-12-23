#!/usr/bin/env python
# coding: utf-8
"""Sequence, contact and geometry decoders paired with structural encoders.

MultiMonoDecoder combines task-specific heads. Geometry heads expose different
coordinate/frame representations; consume their named outputs with the matching
loss utilities, not by assuming every decoder returns Cartesian coordinates.
"""

import copy
import importlib
import torch
from torch_geometric.data import HeteroData
from torch_geometric.nn import GraphNorm, TransformerConv, GATv2Conv, SAGEConv, MFConv, JumpingKnowledge, HeteroConv
import pytorch_lightning as L
import scipy.sparse
import torch.nn.functional as F
import torch.nn as nn
import numpy as np

from foldtree2.src.models.xsatransformer import XSATransformerConv, XSATransformerEncoderLayer
from foldtree2.src.models.chebconv import StableChebConv
from foldtree2.src.models.manifold_hyper_connections import ManifoldHyperConnections

EPS = 1e-6
datadir = '../../datasets/foldtree2/'

from foldtree2.src.losses import *
from foldtree2.src.models.layers import *
from foldtree2.src.models.dynamictan import *
from foldtree2.src.models.quantizers import *
from foldtree2.src.losses.fape import integrate_ca_steps, quaternion_to_rotation_matrix as _shared_quaternion_to_rotation_matrix



def _sincos_logits_to_angles(logits: torch.Tensor, eps: float = EPS) -> torch.Tensor:
	"""Convert paired sin/cos logits into angles in radians.

	The head predicts 6 channels ordered as [sin(phi), cos(phi), sin(psi), cos(psi), sin(omega), cos(omega)].
	Each pair is normalized onto the unit circle before applying atan2.
	"""
	pairs = logits.view(*logits.shape[:-1], 3, 2)
	pairs = pairs / pairs.norm(dim=-1, keepdim=True).clamp_min(eps)
	return torch.atan2(pairs[..., 0], pairs[..., 1])


def _normalize_quaternion(quat: torch.Tensor, eps: float = EPS) -> torch.Tensor:
	"""Normalize quaternion tensor along the last axis."""
	return quat / quat.norm(dim=-1, keepdim=True).clamp_min(eps)


def _quaternion_to_rotation_matrix(quat: torch.Tensor) -> torch.Tensor:
	"""Convert quaternions (w, x, y, z) to rotation matrices."""
	return _shared_quaternion_to_rotation_matrix(_normalize_quaternion(quat))


def _frame_outputs_from_rt_pred(rt_pred: torch.Tensor):
	"""Derive unified frame outputs from a [quat(4), trans(3)] tensor."""
	if rt_pred is None:
		return {
			'quat_pred': None,
			'quat_unit_pred': None,
			'trans_pred': None,
			'trans_local_pred': None,
			'rotmat_pred': None,
			'local_frames_pred': None,
		}

	quat_pred = rt_pred[..., :4]
	trans_pred = rt_pred[..., 4:]
	quat_unit_pred = _normalize_quaternion(quat_pred)
	rotmat_pred = _quaternion_to_rotation_matrix(quat_unit_pred)
	trans_local_pred = torch.einsum('...ij,...j->...i', rotmat_pred.transpose(-1, -2), trans_pred)
	local_frames_pred = torch.cat([rotmat_pred, trans_local_pred.unsqueeze(-1)], dim=-1)

	return {
		'quat_pred': quat_pred,
		'quat_unit_pred': quat_unit_pred,
		'trans_pred': trans_pred,
		'trans_local_pred': trans_local_pred,
		'rotmat_pred': rotmat_pred,
		'local_frames_pred': local_frames_pred,
	}

#encoder super class


class HeteroGAE_geo_Decoder(torch.nn.Module):
	def __init__(self, in_channels = {'res':10 , 'godnode4decoder':5 , 'foldx':23 },
			   	concat_positions = False, hidden_channels={'res_backbone_res': [20, 20, 20]},
				layers = 3,
				FFT2decoder_hidden = 10,
				contactdecoder_hidden = 10,
				ssdecoder_hidden = 10,
				nheads = 3 ,
				Xdecoder_hidden=30, 
				anglesdecoder_hidden=30,
				RTdecoder_hidden=30,
				flavor = None,
				dropout= .001,
				output_fft = False,
				output_rt = False,
				output_angles = False,
				output_ss = False,
				normalize = True,
				residual = True,
				output_edge_logits = False,
				ncat = 16,
				contact_mlp = True ):
		super(HeteroGAE_geo_Decoder, self).__init__()
		# Setting the seed
		L.seed_everything(42)
		
		self.bn = torch.nn.BatchNorm1d(in_channels['res'])

		if concat_positions == True:
			in_channels['res'] = in_channels['res'] + 256
		
		# Ensure that all operations are deterministic on GPU (if used) for reproducibility
		torch.backends.cudnn.deterministic = True
		torch.backends.cudnn.benchmark = False
		self.convs = torch.nn.ModuleList()
		self.norms = torch.nn.ModuleList()
		self.normalize = normalize
		self.concat_positions = concat_positions
		in_channels_orig = copy.deepcopy(in_channels )
		self.hidden_channels = hidden_channels
		self.in_channels = in_channels
		self.nlayers = layers
		self.output_fft = output_fft
		self.dropout = torch.nn.Dropout(p=dropout)
		self.jk = JumpingKnowledge(mode='cat')
		self.residual = residual
		finalout = list(hidden_channels.values())[-1][-1]
		for i in range(layers):
			layer = {}          
			
			for k,edge_type in enumerate( hidden_channels.keys() ):
				edgestr = '_'.join(edge_type)
				datain = edge_type[0]
				dataout = edge_type[2]
				if flavor == 'gat':
					layer[edge_type] =  GATv2Conv( (-1, -1) , hidden_channels[edge_type][i], heads = nheads , concat= False	)
				if flavor == 'mfconv':
					layer[edge_type] = MFConv( (-1, -1)  , hidden_channels[edge_type][i] , max_degree=5  , aggr = 'max' )
				if flavor == 'transformer' or edge_type == ('res','informs','godnode4decoder') or edge_type == ('godnode4decoder','informs','res'):
					layer[edge_type] =  TransformerConv( (-1, -1) , hidden_channels[edge_type][i], heads = nheads , concat= False  ) 
				if flavor == 'xsa_transformer':
					layer[edge_type] = XSATransformerConv((-1, -1), hidden_channels[edge_type][i], heads=nheads, concat=False)
				if flavor == 'sage' :
					layer[edge_type] =  SAGEConv( (-1, -1) , hidden_channels[edge_type][i] ) 
				if flavor == 'cheb':
					layer[edge_type] = StableChebConv(-1 , hidden_channels[edge_type][i] , K=5)
				if k == 0 and i == 0:
					in_channels[dataout] = hidden_channels[edge_type][i]
				if k == 0 and i > 0:
					in_channels[dataout] = hidden_channels[edge_type][i-1]
				if k > 0 and i > 0:                    
					in_channels[dataout] = hidden_channels[edge_type][i]
				if k > 0 and i == 0:
					in_channels[dataout] = hidden_channels[edge_type][i]
			conv = HeteroConv( layer  , aggr='max')
			self.convs.append( conv )
			self.norms.append( GraphNorm(finalout) )
		self.sigmoid = nn.Sigmoid()
		if self.residual == True:
			lastlin = in_channels_orig['res']
		else:
			lastlin = Xdecoder_hidden[-1]

		self.lastlin = lastlin

		self.lin = torch.nn.Sequential(
				torch.nn.Linear( finalout*layers , Xdecoder_hidden[0]),
				torch.nn.GELU(),
				torch.nn.Linear(  Xdecoder_hidden[0], Xdecoder_hidden[1]),
				torch.nn.GELU(),
				torch.nn.Linear(Xdecoder_hidden[1], lastlin),				
				)
		

		self.in2model = torch.nn.Sequential(	
			torch.nn.Linear(in_channels_orig['res'], hidden_channels[('res', 'backbone', 'res')][0] ),
			torch.nn.GELU(),
			torch.nn.Linear(hidden_channels[('res', 'backbone', 'res')][0], hidden_channels[('res', 'backbone', 'res')][0] ),
			torch.nn.Tanh()
		)
		
		if output_fft == True:	
			self.godnodedecoder = torch.nn.Sequential(
					torch.nn.Linear(in_channels['godnode4decoder'] , FFT2decoder_hidden[0]),
					torch.nn.GELU(),
					torch.nn.Linear(FFT2decoder_hidden[0], FFT2decoder_hidden[1] ) ,
					torch.nn.GELU(),
					torch.nn.Linear(FFT2decoder_hidden[1], in_channels['fft2i'] +in_channels['fft2r'] ),
				)
		else:
			self.godnodedecoder = None

		if contact_mlp == True:
			self.contact_mlp = torch.nn.Sequential(
				torch.nn.Dropout(dropout),
				torch.nn.Linear(2*lastlin, contactdecoder_hidden[0]),
				torch.nn.GELU(),
				torch.nn.Linear(contactdecoder_hidden[0], contactdecoder_hidden[1] ) ,
				torch.nn.GELU(),
				torch.nn.Linear(contactdecoder_hidden[1], 1) )
		else:
			self.contact_mlp = None

		if output_rt == True:
			if type(RTdecoder_hidden) is not list:
				RTdecoder_hidden = [RTdecoder_hidden, RTdecoder_hidden]
			#suggest r and t for each residue
			#feed into refinement network
			self.rt_mlp = torch.nn.Sequential(
				torch.nn.Dropout(dropout),
				torch.nn.Linear(lastlin, RTdecoder_hidden[0]),
				torch.nn.GELU(),
				torch.nn.Linear(RTdecoder_hidden[0], RTdecoder_hidden[1] ) ,
				torch.nn.GELU(),
				torch.nn.Linear(RTdecoder_hidden[1], 7) )
		else:
			self.rt_mlp = None

		if output_ss == True:
			self.output_ss = True
			self.ss_mlp = torch.nn.Sequential(
				torch.nn.LayerNorm(lastlin, eps=1e-6),
				torch.nn.Linear(lastlin, 128),
				torch.nn.GELU(),
				torch.nn.Linear(128,64),
				torch.nn.GELU(),
				torch.nn.Linear(64,3)
			)
		else:
			self.output_ss = False
			self.ss_mlp = None

		#add self.contact_temp and self.contact_bias
		self.contact_temp = torch.nn.Parameter( torch.tensor(1.0) )
		self.contact_bias = torch.nn.Parameter( torch.tensor(0.0) )

		if output_angles == True:
			if type(anglesdecoder_hidden) is not list:
				anglesdecoder_hidden = [anglesdecoder_hidden, anglesdecoder_hidden]
			self.angles_mlp = torch.nn.Sequential(
				#torch.nn.Dropout(dropout),
				torch.nn.Linear(lastlin, anglesdecoder_hidden[0]),
				torch.nn.GELU(),
				torch.nn.Linear(anglesdecoder_hidden[0], anglesdecoder_hidden[1] ) ,
				torch.nn.GELU(),
				torch.nn.Linear(anglesdecoder_hidden[1], 6)

			)
		else:
			self.angles_mlp = None

		if output_edge_logits == True:
			self.output_edge_logits = True
			# Distogram supervision uses cross-entropy, so this head must emit raw logits.
			self.edge_logits_mlp = torch.nn.Sequential(
				#layernorm
				torch.nn.LayerNorm(2*lastlin, eps=1e-6),
				torch.nn.Linear(2*lastlin, anglesdecoder_hidden[0]),
				torch.nn.GELU(),
				torch.nn.Linear(anglesdecoder_hidden[0],ncat)
			)
		else:
			self.output_edge_logits = False
			self.edge_logits_mlp = None

	def forward(self, data , contact_pred_index, **kwargs):

		#apply batch norm to res

		xdata, edge_index = data.x_dict, data.edge_index_dict
		xdata['res'] = self.dropout(xdata['res'])
		if self.concat_positions == True:
			xdata['res'] = torch.cat([xdata['res'], data['positions'].x], dim=1)

		#xdata['res'] = self.in2model(xdata['res'])

		#copy z for later concatenation
		inz = xdata['res'].clone()	
		x_dict_list = []
		for i,layer in enumerate(self.convs):
			if i > 0:
				prev = xdata['res'].clone()
			xdata = layer(xdata, edge_index)
			xdata['res'] = F.gelu(xdata['res'])
			xdata['res'] = self.norms[i](xdata['res'])
			if i > 0:
				xdata['res'] = xdata['res'] + prev
			x_dict_list.append(xdata['res'])

		xdata['res'] = self.jk(x_dict_list)
		z = xdata['res']
		z = self.lin(z)
		if self.residual == True:
			z = z + inz
		if self.normalize == True:
			znorm = F.normalize(z, p=2, dim=1)
		else:
			znorm = z
		
		#decoder_in =  torch.cat( [inz,  z] , axis = 1)
		#amino acid prediction removed

		#decode godnode
		fft2_pred = None
		if self.output_fft == True:
			zgodnode = xdata['godnode4decoder']
			fft2_pred = self.godnodedecoder( xdata['godnode4decoder'] )
		else:
			zgodnode = None
		
		rt_pred = None
		if self.rt_mlp is not None:
			rt_pred = self.rt_mlp( torch.cat( [ inz , z ] , axis = 1 ) )
			# Bound quaternion part (first 4 dims) with tanh for numerical stability
			quat = torch.tanh(rt_pred[..., :4])
			rt_pred = torch.cat([quat, rt_pred[..., 4:]], dim=-1)
		frame_outputs = _frame_outputs_from_rt_pred(rt_pred)
		
		ss_pred = None
		if self.ss_mlp is not None:
			ss_pred = self.ss_mlp( z )

		angles = None
		edge_logits = None

		if self.angles_mlp is not None:
			angles = _sincos_logits_to_angles(self.angles_mlp(z))

		if contact_pred_index is None:
			return {
				'edge_probs': None,
				'zgodnode': zgodnode,
				'fft2pred': fft2_pred,
				'rt_pred': rt_pred,
				'quat_pred': frame_outputs['quat_pred'],
				'quat_unit_pred': frame_outputs['quat_unit_pred'],
				'trans_pred': frame_outputs['trans_pred'],
				'trans_local_pred': frame_outputs['trans_local_pred'],
				'rotmat_pred': frame_outputs['rotmat_pred'],
				'local_frames_pred': frame_outputs['local_frames_pred'],
				'angles': angles,
				'edge_logits': edge_logits,
				'ss_pred': ss_pred,
				'z': z,
			}

		else:
			if self.contact_mlp is None:
				score = self.contact_temp * torch.sum( znorm[contact_pred_index[0]] * znorm[contact_pred_index[1]] , axis =1 ) + self.contact_bias
				edge_probs = self.sigmoid( score )
			else:
				edge_scores = self.contact_mlp( torch.concat( [znorm[contact_pred_index[0]], znorm[contact_pred_index[1]] ] , axis = 1 ) ).squeeze()
				edge_probs = self.sigmoid(edge_scores)
			if self.edge_logits_mlp is not None:
				edge_logits = self.edge_logits_mlp( torch.concat( [z[contact_pred_index[0]], z[contact_pred_index[1]] ] , axis = 1 ) ).squeeze()
				edge_logits += self.edge_logits_mlp( torch.concat( [z[contact_pred_index[1]], z[contact_pred_index[0]] ] , axis = 1 ) ).squeeze()
				edge_logits = edge_logits / 2  # Symmetrize logits for undirected edges
				
		if 'init' in kwargs and kwargs['init'] == True:
			# Initialize weights explicitly (Xavier initialization)
			for conv in self.convs:
				for c in conv.convs.values():
					for param in c.parameters():
						if param.dim() > 1:
							nn.init.xavier_uniform_(param)

		return {
			'edge_probs': edge_probs,
			'edge_logits': edge_logits,
			'zgodnode': zgodnode,
			'fft2pred': fft2_pred,
			'rt_pred': rt_pred,
			'quat_pred': frame_outputs['quat_pred'],
			'quat_unit_pred': frame_outputs['quat_unit_pred'],
			'trans_pred': frame_outputs['trans_pred'],
			'trans_local_pred': frame_outputs['trans_local_pred'],
			'rotmat_pred': frame_outputs['rotmat_pred'],
			'local_frames_pred': frame_outputs['local_frames_pred'],
			'angles': angles,
			'ss_pred': ss_pred,
			'z': z,
		}


class CNN_geo_Decoder(torch.nn.Module):
	"""
	Muon-compatible CNN geometry decoder with modular architecture.
	Separates input, body, and head modules for compatibility with Muon optimizer.
	
	- input: Preprocessing and initial transformations (optimized with AdamW)
	- body: CNN convolution layers (weights optimized with Muon, gains/biases with AdamW)
	- head: Prediction heads for various tasks (optimized with AdamW)
	"""
	def __init__(self, in_channels={'res': 10, 'godnode4decoder': 5, 'foldx': 23},
				concat_positions=False, 
				conv_channels=[64, 128, 256],
				kernel_sizes=[3, 3, 3],
				FFT2decoder_hidden=[10, 10],
				contactdecoder_hidden=[10, 10],
				ssdecoder_hidden=[10, 10],
				Xdecoder_hidden=[30, 30], 
				anglesdecoder_hidden=[30, 30],
				RTdecoder_hidden=[30, 30],
				dropout=.01,
				output_fft=False,
				output_rt=False,
				output_angles=False,
				output_ss=False,
				normalize=True,
				residual=True,
				output_edge_logits=False,
				ncat=16,
				contact_mlp=True,
				pool_type='global_mean',
				learn_positions=False,
				**kwargs
				):
		super(CNN_geo_Decoder, self).__init__()
		
		# Setting the seed
		L.seed_everything(42)
		torch.backends.cudnn.deterministic = True
		torch.backends.cudnn.benchmark = False
		
		self.normalize = normalize
		self.concat_positions = concat_positions
		self.learn_positions = learn_positions
		in_channels_orig = copy.deepcopy(in_channels)
		self.output_fft = output_fft
		self.residual = residual
		self.pool_type = pool_type
		self.use_mhc = bool(kwargs.get('use_mhc', False))
		self.mhc_streams = max(1, int(kwargs.get('mhc_streams', 4)))
		self.mhc_sinkhorn_iters = max(1, int(kwargs.get('mhc_sinkhorn_iters', 5)))
		self.mhc_temperature = float(kwargs.get('mhc_temperature', 1.0))
		self.mhc_eps = float(kwargs.get('mhc_eps', 1e-6))
		self.aa_decoder_dropout = float(kwargs.get('aa_decoder_dropout', dropout))
		
		# Determine final output dimension
		if self.residual == True:
			lastlin = in_channels_orig['res']
		else:
			lastlin = Xdecoder_hidden[-1]
		
		self.lastlin = lastlin
		
		# ===================== INPUT MODULE =====================
		# Preprocessing: dropout, initial linear transformation
		
		self.input = nn.ModuleDict()
		
		input_dim = in_channels['res']
		
		if concat_positions:
			input_dim = input_dim + 256
		if learn_positions:
			self.concat_positions = False
			#input_dim = input_dim + 0  # Position_MLP output size only used for distogram encoding
		self.input['dropout'] = nn.Dropout(p=dropout)
		
		self.contact_temp = nn.Parameter(torch.tensor(1.0))  # learnable scale
		self.contact_bias = nn.Parameter(torch.tensor(0.0))
		
		self.input['input_lin'] = nn.Sequential(
			nn.Linear(input_dim, conv_channels[0]),
			SwiGLU(conv_channels[0]),
			nn.Linear(conv_channels[0], conv_channels[0]),
			SwiGLU(conv_channels[0])
		)
		
		# ===================== BODY MODULE =====================
		# CNN layers and LayerNorm (applied after transpose)
		self.body = nn.ModuleDict()
		self.body['convs'] = nn.ModuleList()
		self.body['norms'] = nn.ModuleList()
		self.body['activations'] = nn.ModuleList()
		if self.use_mhc:
			self.body['mhc_layers'] = nn.ModuleList()
		for i, (channels, kernel_size) in enumerate(zip(conv_channels, kernel_sizes)):
			self.body['convs'].append(
				
					nn.Conv1d(
						channels if i == 0 else conv_channels[i-1], 
						channels, 
						kernel_size=kernel_size, 
						padding=kernel_size//2
					)
			)
			self.body['activations'].append(SwiGLU(channels))
			self.body['norms'].append(nn.LayerNorm(channels, eps=1e-6))
			if self.use_mhc:
				self.body['mhc_layers'].append(
					ManifoldHyperConnections(
						d_model=channels,
						num_streams=self.mhc_streams,
						sinkhorn_iters=self.mhc_sinkhorn_iters,
						temperature=self.mhc_temperature,
						eps=self.mhc_eps,
						dropout=dropout,
					)
				)
			
		self.body['lin'] = nn.Sequential(
			nn.Linear(conv_channels[len(kernel_sizes)-1], Xdecoder_hidden[0]),
			nn.GELU(),
			nn.Linear(Xdecoder_hidden[0], Xdecoder_hidden[1]),
			nn.GELU(),
			nn.Linear(Xdecoder_hidden[1], lastlin),
		)
		
		# ===================== HEAD MODULE =====================
		# All prediction heads (contact, angles, ss, rt, etc.)
		self.head = nn.ModuleDict()
		
		# FFT/Godnode decoder
		if output_fft:
			self.head['godnodedecoder'] = nn.Sequential(
				nn.Linear(in_channels['godnode4decoder'], FFT2decoder_hidden[0]),
				nn.GELU(),
				nn.Linear(FFT2decoder_hidden[0], FFT2decoder_hidden[1]),
				nn.GELU(),
				nn.Linear(FFT2decoder_hidden[1], in_channels['fft2i'] + in_channels['fft2r']),
			)
		
		
		# Rotation-translation prediction
		if output_rt:
			if not isinstance(RTdecoder_hidden, list):
				RTdecoder_hidden = [RTdecoder_hidden, RTdecoder_hidden]
			self.head['rt_mlp'] = nn.Sequential(
				nn.Dropout(dropout),
				nn.Linear(lastlin, RTdecoder_hidden[0]),
				nn.GELU(),
				nn.Linear(RTdecoder_hidden[0], RTdecoder_hidden[1]),
				nn.GELU(),
				nn.Linear(RTdecoder_hidden[1], 7)
			)
		
		# Secondary structure prediction
		if output_ss:
			self.head['ss_mlp'] = nn.Sequential(
				nn.LayerNorm(lastlin, eps=1e-6),
				nn.Linear(lastlin, anglesdecoder_hidden[0]),
				nn.GELU(),
				nn.Linear(anglesdecoder_hidden[0], anglesdecoder_hidden[1]),
				nn.GELU(),
				nn.Linear(anglesdecoder_hidden[1], 3),
				#nn.Softmax(dim=-1)
			)
		
		# Bond angles prediction
		if output_angles:
			if not isinstance(anglesdecoder_hidden, list):
				anglesdecoder_hidden = [anglesdecoder_hidden, anglesdecoder_hidden]
			self.head['angles_mlp'] = nn.Sequential(
				nn.Linear(lastlin, anglesdecoder_hidden[0]),
				nn.GELU(),
				nn.Linear(anglesdecoder_hidden[0], anglesdecoder_hidden[1]),
				nn.GELU(),
				nn.Linear(anglesdecoder_hidden[1], 6)
			)
		
		# Edge logits prediction
		if output_edge_logits:
			# Distogram supervision uses cross-entropy, so this head must emit raw logits.
			self.head['edge_logits_mlp'] = nn.Sequential(
				nn.LayerNorm(2*lastlin + 64 if self.learn_positions else 2*lastlin, eps=1e-6),
				#if learn positions, then lastlin is larger by 32 * 2
				nn.Linear(2*lastlin + 64 if self.learn_positions else 2*lastlin , anglesdecoder_hidden[0]),
				SwiGLU(anglesdecoder_hidden[1] if len(anglesdecoder_hidden) > 1 else anglesdecoder_hidden[0]),
				nn.Linear(anglesdecoder_hidden[0], anglesdecoder_hidden[1]),
				SwiGLU(anglesdecoder_hidden[2] if len(anglesdecoder_hidden) > 2 else anglesdecoder_hidden[1]),
				nn.Linear(anglesdecoder_hidden[2] if len(anglesdecoder_hidden) > 2 else anglesdecoder_hidden[1], ncat)
			)
		if learn_positions:
			self.head['position_mlp'] = Position_MLP(in_channels=256, hidden_channels=[128,128,128], out_channels=32, dropout=dropout)
		self.sigmoid = nn.Sigmoid()
	
	def forward(self, data, contact_pred_index, **kwargs):
		xdata, _ = data.x_dict, data.edge_index_dict
		x = xdata['res']
		
		# ===================== INPUT PROCESSING =====================
		x = self.input['dropout'](x)
		
		if self.concat_positions:
			x = torch.cat([x, data['positions'].x], dim=1)
		
		# Initial linear transformation
		x = self.input['input_lin'](x)
		
		# Copy for residual connection
		inz = x.clone()
		
		# ===================== BODY PROCESSING =====================
		# Handle batched data for CNN
		batch = data['res'].batch if hasattr(data['res'], 'batch') and data['res'].batch is not None else None
		
		if batch is not None:
			# Group by batch
			num_graphs = batch.max().item() + 1
			x_list = []
			# Older production checkpoints predate the serialized activation
			# ModuleList. Their convolution stack was conv -> LayerNorm.
			activations = self.body['activations'] if 'activations' in self.body else [None] * len(self.body['convs'])
			for i in range(num_graphs):
				mask = batch == i
				x_batch = x[mask]  # Shape: (seq_len, features)
				# Transpose for Conv1d: (features, seq_len)
				x_batch = x_batch.transpose(0, 1).unsqueeze(0)  # (1, features, seq_len)
				# Apply CNN layers
				for layer_idx, (conv, norm, activation) in enumerate(zip(self.body['convs'], self.body['norms'], activations)):
					x_batch = conv(x_batch)
					
					if self.residual:
						xin = x_batch.clone()
					
					# Transpose for LayerNorm: (1, seq_len, features)
					x_batch = x_batch.transpose(1, 2)
					if activation is not None:
						x_batch = activation(x_batch)
					x_batch = norm(x_batch)
					if getattr(self, 'use_mhc', False):
						mhc_layer = self.body['mhc_layers'][layer_idx]
						stream_state = mhc_layer.init_streams(x_batch)
						stream_state = mhc_layer.step(stream_state, x_batch, residual=False)
						x_batch = mhc_layer.readout(stream_state)
					# Transpose back for next conv: (1, features, seq_len)
					x_batch = x_batch.transpose(1, 2)
					if self.residual:
						x_batch = x_batch + xin
				# Transpose back and remove batch dimension
				x_batch = x_batch.squeeze(0).transpose(0, 1)  # (seq_len, features)
				x_list.append(x_batch)

			
			x = torch.cat(x_list, dim=0)
		else:
			# Single graph case
			x = x.transpose(0, 1).unsqueeze(0)  # (1, features, seq_len)
			
			activations = self.body['activations'] if 'activations' in self.body else [None] * len(self.body['convs'])
			for layer_idx, (conv, norm, activation) in enumerate(zip(self.body['convs'], self.body['norms'], activations)):
				if self.residual:
					xin = x.clone()			
				x = conv(x)
				# Transpose for LayerNorm: (1, seq_len, features)
				x = x.transpose(1, 2)
				if activation is not None:
					x = activation(x)
				x = norm(x)
				if getattr(self, 'use_mhc', False):
					mhc_layer = self.body['mhc_layers'][layer_idx]
					stream_state = mhc_layer.init_streams(x)
					stream_state = mhc_layer.step(stream_state, x, residual=False)
					x = mhc_layer.readout(stream_state)
				# Transpose back for next conv: (1, features, seq_len)
				x = x.transpose(1, 2)
				if self.residual:
					x = x + xin
			
			x = x.squeeze(0).transpose(0, 1)  # (seq_len, features)
		
		# Final linear transformation
		z = self.body['lin'](x)
		
		if self.normalize:
			#znorm = z / (torch.norm(z, dim=1, keepdim=True) + 1e-6)
			znorm = F.normalize(z, p=2, dim=1)
		else:
			znorm = z
		# ===================== HEAD PROCESSING =====================
		# Godnode/FFT decoder
		fft2_pred = None
		if 'godnodedecoder' in self.head:
			zgodnode = xdata['godnode4decoder']
			fft2_pred = self.head['godnodedecoder'](xdata['godnode4decoder'])
		else:
			zgodnode = None
		
		# Rotation-translation prediction
		rt_pred = None
		if 'rt_mlp' in self.head:
			rt_pred = self.head['rt_mlp'](torch.cat([inz, z], axis=1))
			# Bound quaternion part (first 4 dims) with tanh for numerical stability
			quat = torch.tanh(rt_pred[..., :4])
			rt_pred = torch.cat([quat, rt_pred[..., 4:]], dim=-1)
		frame_outputs = _frame_outputs_from_rt_pred(rt_pred)
		
		# Secondary structure prediction
		ss_pred = None
		if 'ss_mlp' in self.head:
			ss_pred = self.head['ss_mlp'](z)
		
		# Bond angles prediction
		angles = None
		if 'angles_mlp' in self.head:
			angles = _sincos_logits_to_angles(self.head['angles_mlp'](z))
		
		# Contact prediction
		edge_logits = None
		if contact_pred_index is None:
			return {
				'edge_probs': None,
				'zgodnode': zgodnode,
				'fft2pred': fft2_pred,
				'rt_pred': rt_pred,
				'quat_pred': frame_outputs['quat_pred'],
				'quat_unit_pred': frame_outputs['quat_unit_pred'],
				'trans_pred': frame_outputs['trans_pred'],
				'trans_local_pred': frame_outputs['trans_local_pred'],
				'rotmat_pred': frame_outputs['rotmat_pred'],
				'local_frames_pred': frame_outputs['local_frames_pred'],
				'angles': angles,
				'edge_logits': edge_logits,
				'ss_pred': ss_pred,
				'z': z,
			}
		else:
			#https://arxiv.org/pdf/1709.05454
			#Statistical inference on random dot product graphs: a survey
			score = self.contact_temp * (znorm[contact_pred_index[0]] * znorm[contact_pred_index[1]]).sum(dim=-1) + self.contact_bias
			edge_probs = self.sigmoid(score)
			#make sure to clamp edge_probs to avoid log(0) in loss
			edge_probs = torch.clamp(edge_probs, min=1e-6, max=1-1e-6)

			if 'edge_logits_mlp' in self.head:
				if self.learn_positions:
					pos_enc = self.head['position_mlp'](data['positions'].x)
					edge_logits = self.head['edge_logits_mlp'](
						torch.concat([z[contact_pred_index[0]], z[contact_pred_index[1]], 
									  pos_enc[contact_pred_index[0]], pos_enc[contact_pred_index[1]]], axis=1)
					).squeeze()
					edge_logits += self.head['edge_logits_mlp'](
						torch.concat([z[contact_pred_index[1]], z[contact_pred_index[0]], 
									  pos_enc[contact_pred_index[1]], pos_enc[contact_pred_index[0]]], axis=1)
					).squeeze()
					edge_logits = edge_logits / 2  # Symmetrize logits for undirected edges
					# If learn_positions is True, the input to edge_logits_mlp includes positional encodings, so we concatenate those as well. The MLP will learn to use them if helpful
				else:
					edge_logits = self.head['edge_logits_mlp'](
						torch.concat([z[contact_pred_index[0]], z[contact_pred_index[1]] ], axis=1)
					).squeeze()
					edge_logits += self.head['edge_logits_mlp'](
						torch.concat([z[contact_pred_index[1]], z[contact_pred_index[0]] ], axis=1)
					).squeeze()
					edge_logits = edge_logits / 2  # Symmetrize logits for undirected edges
		
		# Weight initialization
		if 'init' in kwargs and kwargs['init']:
			for conv in self.body['convs']:
				for param in conv.parameters():
					if param.dim() > 1:
						nn.init.xavier_uniform_(param)
		
		return {
			'edge_probs': edge_probs,
			'edge_logits': edge_logits,
			'zgodnode': zgodnode,
			'fft2pred': fft2_pred,
			'rt_pred': rt_pred,
			'quat_pred': frame_outputs['quat_pred'],
			'quat_unit_pred': frame_outputs['quat_unit_pred'],
			'trans_pred': frame_outputs['trans_pred'],
			'trans_local_pred': frame_outputs['trans_local_pred'],
			'rotmat_pred': frame_outputs['rotmat_pred'],
			'local_frames_pred': frame_outputs['local_frames_pred'],
			'angles': angles,
			'ss_pred': ss_pred,
			'z': z,
		}



class CNN_AA_Decoder(torch.nn.Module):
	"""
	CNN-based Amino Acid Decoder with modular architecture.
	Uses CNN layers for sequence processing instead of Transformer.
	
	- input: Preprocessing and initial projection
	- body: CNN convolution layers for sequence modeling
	- head: Prediction heads for amino acid and optional secondary structure prediction
	"""
	def __init__(
		self,
		in_channels={'res': 10},
		conv_channels=[128, 256, 512],
		kernel_sizes=[3, 3, 3],
		AAdecoder_hidden=[256, 128, 64],
		ssdecoder_hidden=[256, 128, 64],
		concat_positions=True,
		dropout=0.01,
		normalize=True,
		residual=True,
		learn_positions=False,
		amino_mapper=None,
		output_ss=False,
		**kwargs
	):
		super(CNN_AA_Decoder, self).__init__()
		L.seed_everything(42)

		self.concat_positions = concat_positions
		self.learn_positions = learn_positions
		self.normalize = normalize
		self.residual = residual
		self.amino_acid_indices = amino_mapper
		self.output_ss = output_ss
		
		input_dim = in_channels['res']
		if concat_positions:
			input_dim = input_dim + 256
		if learn_positions:
			self.concat_positions = False
			input_dim = input_dim + 32

		# ===================== INPUT MODULE =====================
		# Preprocessing and initial projection
		self.input = nn.ModuleDict()
		
		self.input['dropout'] = nn.Dropout(dropout)
		
		if learn_positions:
			self.input['position_mlp'] = Position_MLP(in_channels=256, hidden_channels=[128, 128, 128], out_channels=32, dropout=dropout)
		
		self.input['proj'] = nn.Sequential(
			nn.Linear(input_dim, conv_channels[0]),
			nn.GELU(),
			nn.Linear(conv_channels[0], conv_channels[0]),
			nn.GELU(),
		)

		# ===================== BODY MODULE =====================
		# CNN layers for sequence processing
		self.body = nn.ModuleDict()
		self.body['convs'] = nn.ModuleList()
		self.body['norms'] = nn.ModuleList()
		
		for i, (channels, kernel_size) in enumerate(zip(conv_channels, kernel_sizes)):
			self.body['convs'].append(
				nn.Conv1d(
					channels if i == 0 else conv_channels[i-1], 
					channels, 
					kernel_size=kernel_size, 
					padding=kernel_size//2
				)
			)
			self.body['norms'].append(nn.LayerNorm(channels, eps=1e-6))
		
		# Final linear transformation back to input-like dimension
		if self.residual:
			self.body['lin'] = nn.Sequential(
				nn.Linear(conv_channels[-1], input_dim),
				nn.GELU(),
				nn.Linear(input_dim, input_dim),
			)

		# ===================== HEAD MODULE =====================
		# Amino acid and secondary structure prediction heads
		self.head = nn.ModuleDict()
		
		# Amino acid prediction head (CNN-based)
		self.head['aa_cnn'] = nn.Sequential(
			#nn.LayerNorm(conv_channels[-1], eps=1e-6),
			nn.Conv1d(conv_channels[-1], AAdecoder_hidden[0], kernel_size=3, padding=1),
			nn.GELU(),
			nn.Conv1d(AAdecoder_hidden[0], AAdecoder_hidden[1], kernel_size=3, padding=1),
			nn.GELU(),
			nn.Conv1d(AAdecoder_hidden[1], AAdecoder_hidden[2] if len(AAdecoder_hidden) > 2 else AAdecoder_hidden[1], kernel_size=3, padding=1),
			nn.GELU(),
			nn.Conv1d(AAdecoder_hidden[2] if len(AAdecoder_hidden) > 2 else AAdecoder_hidden[1], 20, kernel_size=1),  # 20 amino acids
			#nn.Softmax(dim=1)  # Probabilities for amino acid classes
		)
		
		# Optional secondary structure prediction head
		if output_ss:
			self.head['ss_cnn'] = nn.Sequential(
				#nn.LayerNorm(conv_channels[-1], eps=1e-6),
				nn.Conv1d(conv_channels[-1], ssdecoder_hidden[0], kernel_size=3, padding=1),
				nn.GELU(),
				nn.Conv1d(ssdecoder_hidden[0], ssdecoder_hidden[1], kernel_size=3, padding=1),
				nn.GELU(),
				nn.Conv1d(ssdecoder_hidden[1], ssdecoder_hidden[2] if len(ssdecoder_hidden) > 2 else ssdecoder_hidden[1], kernel_size=3, padding=1),
				nn.GELU(),
				nn.Conv1d(ssdecoder_hidden[2] if len(ssdecoder_hidden) > 2 else ssdecoder_hidden[1], 3, kernel_size=1),  # 3 SS classes
				#nn.Softmax(dim=1)  # Probabilities for SS classes
			)

	def forward(self, data, **kwargs):
		x = data.x_dict['res']
		
		# ===================== INPUT PROCESSING =====================
		if self.concat_positions:
			x = torch.cat([x, data['positions'].x], dim=1)
		if self.learn_positions:
			pos_enc = self.input['position_mlp'](data['positions'].x)
			x = torch.cat([x, pos_enc], dim=1)
		
		inz = x.clone()
		x = self.input['dropout'](x)
		x = self.input['proj'](x)
		
		# ===================== BODY PROCESSING =====================
		# Handle batched data for CNN
		batch = data['res'].batch if hasattr(data['res'], 'batch') and data['res'].batch is not None else None
		
		if batch is not None:
			# Group by batch
			num_graphs = batch.max().item() + 1
			x_list = []
			for i in range(num_graphs):
				mask = batch == i
				x_batch = x[mask]  # Shape: (seq_len, features)
				
				# Transpose for Conv1d: (features, seq_len)
				x_batch = x_batch.transpose(0, 1).unsqueeze(0)  # (1, features, seq_len)
				
				# Apply CNN layers
				for conv, norm in zip(self.body['convs'], self.body['norms']):
					x_batch = conv(x_batch)
					x_batch = F.silu(x_batch)
					# Transpose for LayerNorm: (1, seq_len, features)
					x_batch = x_batch.transpose(1, 2)
					x_batch = norm(x_batch)
					# Transpose back for next conv: (1, features, seq_len)
					x_batch = x_batch.transpose(1, 2)
				
				# Transpose back and remove batch dimension
				x_batch = x_batch.squeeze(0).transpose(0, 1)  # (seq_len, features)
				x_list.append(x_batch)
			
			# Concatenate back
			x = torch.cat(x_list, dim=0)
		else:
			# Single graph case
			x = x.transpose(0, 1).unsqueeze(0)  # (1, features, seq_len)
			
			for conv, norm in zip(self.body['convs'], self.body['norms']):
				x = conv(x)
				x = F.silu(x)
				# Transpose for LayerNorm: (1, seq_len, features)
				x = x.transpose(1, 2)
				x = norm(x)
				# Transpose back for next conv: (1, features, seq_len)
				x = x.transpose(1, 2)
			
			x = x.squeeze(0).transpose(0, 1)  # (seq_len, features)
		
		# Apply residual connection
		if self.residual:
			x = x + self.body['lin'](x)
		
		# Apply normalization
		if self.normalize:
			x = F.normalize(x, p=2, dim=-1)
		
		# ===================== HEAD PROCESSING =====================
		ss_pred = None
		
		# Amino acid prediction
		# Prepare for Conv1d: (batch, channels, seq_len) but since we have individual sequences, handle per sequence
		if batch is not None:
			aa_list = []
			ss_list = []
			for i in range(num_graphs):
				mask = batch == i
				seq_len = mask.sum().item()
				x_seq = x[mask]  # (seq_len, features)
				
				# Transpose for Conv1d: (features, seq_len) -> (1, features, seq_len)
				x_cnn = x_seq.transpose(0, 1).unsqueeze(0)
				
				# AA prediction
				aa_out = self.head['aa_cnn'](x_cnn)  # (1, 20, seq_len)
				aa_out = aa_out.permute(2, 0, 1).squeeze(1)  # (seq_len, 20)
				aa_list.append(aa_out)
				
				# SS prediction if enabled
				if self.output_ss and 'ss_cnn' in self.head:
					ss_out = self.head['ss_cnn'](x_cnn)  # (1, 3, seq_len)
					ss_out = ss_out.permute(2, 0, 1).squeeze(1)  # (seq_len, 3)
					ss_list.append(ss_out)
			
			aa = torch.cat(aa_list, dim=0)
			if ss_list:
				ss_pred = torch.cat(ss_list, dim=0)
		else:
			# Single sequence case
			x_cnn = x.transpose(0, 1).unsqueeze(0)  # (1, features, seq_len)
			
			# AA prediction
			aa = self.head['aa_cnn'](x_cnn)  # (1, 20, seq_len)
			aa = aa.permute(2, 0, 1).squeeze(1)  # (seq_len, 20)
			
			# SS prediction if enabled
			if self.output_ss and 'ss_cnn' in self.head:
				ss_pred = self.head['ss_cnn'](x_cnn)  # (1, 3, seq_len)
				ss_pred = ss_pred.permute(2, 0, 1).squeeze(1)  # (seq_len, 3)
		
		return {'aa': aa, 'ss_pred': ss_pred}
	
	def x_to_amino_acid_sequence(self, x_r):
		indices = torch.argmax(x_r, dim=1)
		amino_acid_sequence = ''.join(self.amino_acid_indices[idx.item()] for idx in indices)
		return amino_acid_sequence




class Transformer_AA_Decoder(torch.nn.Module):
	"""
	Muon-compatible Transformer amino acid decoder with modular architecture.
	Separates input, body, and head modules for compatibility with Muon optimizer.
	
	- input: Preprocessing and initial projection (optimized with AdamW)
	- body: Transformer encoder layers (weights optimized with Muon, gains/biases with AdamW)
	- head: DNN/CNN decoders for amino acid prediction (optimized with AdamW)
	"""
	def __init__(
		self,
		in_channels={'res': 10},
		hidden_channels={'res_backbone_res': [20, 20, 20]},
		xdim=20,
		concat_positions=True,
		nheads=4,
		layers=2,
		AAdecoder_hidden=[128, 64, 32],
		amino_mapper=None,
		dropout=0.001,
		normalize=True,
		residual=True,
		learn_positions=False,
		**kwargs
	):
		super(Transformer_AA_Decoder, self).__init__()
		L.seed_everything(42)

		self.concat_positions = concat_positions
		self.learn_positions = learn_positions
		self.normalize = normalize
		self.residual = residual
		self.amino_acid_indices = amino_mapper
		self.aa_decoder_dropout = float(kwargs.get('aa_decoder_dropout', dropout))
		self.use_mhc = bool(kwargs.get('use_mhc', False))
		self.mhc_streams = max(1, int(kwargs.get('mhc_streams', 4)))
		self.mhc_sinkhorn_iters = max(1, int(kwargs.get('mhc_sinkhorn_iters', 5)))
		self.mhc_temperature = float(kwargs.get('mhc_temperature', 1.0))
		self.mhc_eps = float(kwargs.get('mhc_eps', 1e-6))
		
		input_dim = in_channels['res']
		if concat_positions:
			input_dim = input_dim + 256
		if learn_positions:
			self.concat_positions = False
			input_dim = input_dim + 32
		d_model = hidden_channels[('res', 'backbone', 'res')][0]

		print(
			f"Transformer_AA_Decoder: d_model={d_model}, nheads={nheads}, layers={layers}, "
			f"dropout={dropout}, aa_decoder_dropout={self.aa_decoder_dropout}, "
			f"use_mhc={self.use_mhc}, mhc_streams={self.mhc_streams if self.use_mhc else 1}"
		)

		# ===================== INPUT MODULE =====================
		# Preprocessing and initial projection
		self.input = nn.ModuleDict()
		
		self.input['dropout'] = nn.Dropout(dropout)
		
		if learn_positions:
			self.input['position_mlp'] = Position_MLP(in_channels=256, hidden_channels=[128, 128, 128], out_channels=32, dropout=dropout)
		
		self.input['proj'] = nn.Sequential(
			nn.Linear(input_dim, d_model),
			nn.GELU(),
			nn.Linear(d_model, d_model),
			nn.GELU(),
			#nn.Tanh(),
		)

		# ===================== BODY MODULE =====================
		# Transformer encoder layers
		self.body = nn.ModuleDict()
		
		encoder_layer = nn.TransformerEncoderLayer(
			d_model=d_model, 
			nhead=nheads, 
			dropout=dropout
		)

		if kwargs.get('use_xsatransformer', False):
			encoder_layer = XSATransformerEncoderLayer(
				d_model=d_model,
				nhead=nheads,
				dropout=dropout,
				batch_first=False,   # same default as nn.TransformerEncoderLayer
			)

		self.body['transformer_encoder'] = nn.TransformerEncoder(
			encoder_layer, 
			num_layers=layers
		)

		if self.use_mhc:
			self.body['mhc'] = ManifoldHyperConnections(
				d_model=d_model,
				num_streams=self.mhc_streams,
				sinkhorn_iters=self.mhc_sinkhorn_iters,
				temperature=self.mhc_temperature,
				eps=self.mhc_eps,
				dropout=dropout,
			)
		
		if self.residual:
			self.body['dmodel2input'] = nn.Sequential(
				nn.Linear(d_model, input_dim),
				nn.GELU(),
				nn.Linear(input_dim, d_model),
			)

		# ===================== HEAD MODULE =====================
		# Amino acid prediction heads
		self.head = nn.ModuleDict()
		
		# Optional CNN decoder
		if use_cnn_decoder := kwargs.get('use_cnn_decoder', False):
			self.head['prenorm'] = nn.LayerNorm(d_model, eps=1e-6)
			self.head['cnn_decoder'] = nn.Sequential(
				# Conv1d expects (batch, channels, seq_len)
				nn.Conv1d(d_model, AAdecoder_hidden[0], kernel_size=3, padding=1),
				nn.GELU(),
				nn.Dropout(self.aa_decoder_dropout),
				nn.Conv1d(AAdecoder_hidden[0], AAdecoder_hidden[1], kernel_size=3, padding=1),
				nn.GELU(),
				nn.Dropout(self.aa_decoder_dropout),
				nn.Conv1d(AAdecoder_hidden[1], AAdecoder_hidden[2], kernel_size=3, padding=1),
				nn.GELU(),
				nn.Dropout(self.aa_decoder_dropout),
				nn.Conv1d(AAdecoder_hidden[2], 20, kernel_size=1),
				#nn.Softmax(dim=-1)
			)
		else:
			# DNN decoder for amino acid prediction
			self.head['dnn_decoder'] = nn.Sequential(
				nn.Linear(d_model, AAdecoder_hidden[0]),
				nn.GELU(),
				nn.Dropout(self.aa_decoder_dropout),
				nn.Linear(AAdecoder_hidden[0], AAdecoder_hidden[1]),
				nn.GELU(),
				nn.Dropout(self.aa_decoder_dropout),
				nn.Linear(AAdecoder_hidden[1], AAdecoder_hidden[2]),
				nn.GELU(),
				nn.Dropout(self.aa_decoder_dropout),
				nn.Linear(AAdecoder_hidden[2], 20),
				#nn.Softmax(dim=-1)
			)
		
		# Optional secondary structure prediction head
		if output_ss := kwargs.get('output_ss', False):
			self.head['ss_head'] = nn.Sequential(
				nn.Linear(d_model, AAdecoder_hidden[0]),
				nn.GELU(),
				nn.Dropout(self.aa_decoder_dropout),
				nn.Linear(AAdecoder_hidden[0], AAdecoder_hidden[1]),
				nn.GELU(),
				nn.Dropout(self.aa_decoder_dropout),
				nn.Linear(AAdecoder_hidden[1], AAdecoder_hidden[2]),
				nn.GELU(),
				nn.Dropout(self.aa_decoder_dropout),
				nn.Linear(AAdecoder_hidden[2], 3),
				#nn.Softmax(dim=-1)
			)

	def forward(self, data, **kwargs):
		x = data.x_dict['res']
		
		# ===================== INPUT PROCESSING =====================
		if self.concat_positions:
			x = torch.cat([x, data['positions'].x], dim=1)
		if self.learn_positions:
			pos_enc = self.input['position_mlp'](data['positions'].x)
			x = torch.cat([x, pos_enc], dim=1)
		
		inz = x.clone()
		x = self.input['dropout'](x)
		x = self.input['proj'](x)
		
		# ===================== BODY PROCESSING =====================
		# Transformer expects (seq_len, batch, d_model)
		try:
			batch = data['res'].batch
		except:
			batch = None
				
		if batch is not None:
			# Find the number of graphs in the batch
			num_graphs = batch.max().item() + 1
			# Split x into a list of tensors, one per graph
			x_split = [x[batch == i] for i in range(num_graphs)]
			# Pad sequences to the same length
			max_len = max([xi.shape[0] for xi in x_split])
			padded = []
			for xi in x_split:
				pad_len = max_len - xi.shape[0]
				if pad_len > 0:
					xi = torch.cat([xi, torch.zeros(pad_len, xi.shape[1], device=xi.device, dtype=xi.dtype)], dim=0)
				padded.append(xi)
			x = torch.stack(padded, dim=1)  # (seq_len, batch, d_model)
		else:
			x = x.unsqueeze(1)  # (seq_len, 1, d_model)
		
		# Apply transformer / mHC transformer path
		if self.use_mhc and 'mhc' in self.body:
			stream_state = self.body['mhc'].init_streams(x)
			for layer in self.body['transformer_encoder'].layers:
				x_layer = self.body['mhc'].readout(stream_state, for_block=True)
				h = layer(x_layer)
				stream_state = self.body['mhc'].step(stream_state, h, residual=self.residual)
			x = self.body['mhc'].readout(stream_state)
			if getattr(self.body['transformer_encoder'], 'norm', None) is not None:
				x = self.body['transformer_encoder'].norm(x)
		else:
			x = self.body['transformer_encoder'](x)  # (seq_len, batch, d_model)
			
			# Keep legacy residual projection behavior on the non-mHC path.
			if self.residual and 'dmodel2input' in self.body:
				x = x + self.body['dmodel2input'](x)
		
		# Apply normalization
		if self.normalize:
			x = F.normalize(x, p=2, dim=-1)
		
		# ===================== HEAD PROCESSING =====================
		if batch is not None:
			# Remove padding and concatenate results for all graphs in the batch
			aa_list = []
			ss_list = []
			for i, xi in enumerate(x.split(1, dim=1)):  # xi: (seq_len, 1, d_model)
				# Remove batch dimension and padding
				seq_len = (batch == i).sum().item()
				
				if 'cnn_decoder' in self.head:
					# Apply CNN decoder
					xi = self.head['prenorm'](xi.squeeze(1))  # (seq_len, d_model)
					if 'ss_head' in self.head:
						ss_list.append(self.head['ss_head'](xi[:seq_len, :]))
					xi_cnn = xi.permute(1, 0).unsqueeze(0)  # (1, d_model, seq_len)
					xi_cnn = self.head['cnn_decoder'](xi_cnn)  # (1, 20, seq_len)
					xi_cnn = xi_cnn.permute(2, 0, 1).squeeze(1)  # (seq_len, 20)
					aa_list.append(xi_cnn[:seq_len, :])
				else:
					aa_list.append(self.head['dnn_decoder'](xi[:seq_len, 0]))
					if 'ss_head' in self.head:
						ss_list.append(self.head['ss_head'](xi[:seq_len, 0]))
			
			aa = torch.cat(aa_list, dim=0)
			ss = torch.cat(ss_list, dim=0) if ss_list else None
			return {'aa': aa, 'ss_pred': ss}
		else:
			ss = None
			if 'cnn_decoder' in self.head:
				# Apply CNN decoder
				x = self.head['prenorm'](x)
				if 'ss_head' in self.head:
					ss = self.head['ss_head'](x)
				x_cnn = x.permute(1, 2, 0)  # (batch, d_model, seq_len)
				x_cnn = self.head['cnn_decoder'](x_cnn)  # (batch, 20, seq_len)
				x_cnn = x_cnn.permute(2, 0, 1)  # (seq_len, batch, 20)
				aa = x_cnn.squeeze(1)  # (seq_len, 20)
			else:
				aa = self.head['dnn_decoder'](x)
				if 'ss_head' in self.head:
					ss = self.head['ss_head'](x)
			return {'aa': aa, 'ss_pred': ss}
	
	def x_to_amino_acid_sequence(self, x_r):
		indices = torch.argmax(x_r, dim=1)
		amino_acid_sequence = ''.join(self.amino_acid_indices[idx.item()] for idx in indices)
		return amino_acid_sequence




class Transformer_Geometry_Decoder(torch.nn.Module):
	"""
	Muon-compatible Transformer geometry decoder with modular architecture.
	Separates input, body, and head modules for compatibility with Muon optimizer.
	
	- input: Preprocessing and initial projection (optimized with AdamW)
	- body: Transformer encoder layers (weights optimized with Muon, gains/biases with AdamW)
	- head: Prediction heads for rotation-translation, secondary structure, and bond angles (optimized with AdamW)
	"""
	def __init__(
		self,
		in_channels={'res': 10},
		hidden_channels={'res_backbone_res': [20, 20, 20]},
		concat_positions=True,
		nheads=4,
		layers=2,
		RTdecoder_hidden=[128, 64, 32],
		rotationdecoder_hidden=None,
		castepdecoder_hidden=None,
		ssdecoder_hidden=[128, 64, 32],
		anglesdecoder_hidden=[128, 64, 32],
		dropout=0.01,
		normalize=True,
		residual=True,
		learn_positions=False,
		output_rt=True,
		output_ca_steps=True,
		output_ss=True,
		output_angles=True,
		output_edge_logits=False,
		distogram_bins=16,
		distogram_hidden=None,
		output_burial=False,
		burial_bins=3,
		output_torsion_bins=False,
		torsion_bins=12,
		output_torsion_angle=False,
		output_aa=False,
		aa_num_classes=20,
		aa_hidden=None,
		**kwargs
	):
		super().__init__()
		L.seed_everything(42)

		self.concat_positions = concat_positions
		self.learn_positions = learn_positions
		self.normalize = normalize
		self.residual = residual
		self.output_rt = output_rt
		self.output_ca_steps = output_ca_steps
		self.output_ss = output_ss
		self.output_angles = output_angles
		# Distogram (pairwise distance-bin) supervision is decoupled from any
		# contact head: dedicated head on the transformer encoder output, raw
		# logits for cross-entropy (see `pair_edge_logits`).
		self.output_edge_logits = bool(output_edge_logits)
		self.distogram_bins = max(2, int(distogram_bins))
		self._distogram_hidden = distogram_hidden
		# Burial (neighbor-count class) and CA torsion supervision heads ride on
		# the same transformer encoder output. Targets live in the dataset as
		# 'burial_bin' / 'torsion_bin' tracks (see pdbgraphmk2); the torsion
		# angle head regresses the CA pseudo-dihedral in radians.
		self.output_burial = bool(output_burial)
		self.burial_bins = max(2, int(burial_bins))
		self.output_torsion_bins = bool(output_torsion_bins)
		self.torsion_bins = max(2, int(torsion_bins))
		self.output_torsion_angle = bool(output_torsion_angle)
		# CNN-based amino-acid head: Conv1d stack over the per-residue encoder
		# output (sequence order preserved per chain). Emits 'aa' logits
		# [N, aa_num_classes], consumed by trainer-side AA supervision and by
		# the SE3 AA-identity conditioning path.
		self.output_aa = bool(output_aa)
		self.aa_num_classes = max(2, int(aa_num_classes))
		self._aa_hidden = aa_hidden
		
		input_dim = in_channels['res']
		if learn_positions:
			# Learn a compact positional embedding instead of concatenating raw positions.
			self.concat_positions = False
			input_dim = input_dim + 32
		elif concat_positions:
			input_dim = input_dim + 256
		d_model = hidden_channels[('res', 'backbone', 'res')][0]

		print(f"Transformer_Geometry_Decoder: d_model={d_model}, nheads={nheads}, layers={layers}, dropout={dropout}")

		# ===================== INPUT MODULE =====================
		# Preprocessing and initial projection
		self.input = nn.ModuleDict()
		
		self.input['dropout'] = nn.Dropout(dropout)
		
		if learn_positions:
			self.input['position_mlp'] = Position_MLP(in_channels=256, hidden_channels=[128, 128 , 128], out_channels=32, dropout=dropout)
		
		self.input['proj'] = nn.Sequential(
			nn.Linear(input_dim, d_model),
			nn.GELU(),
			nn.Linear(d_model, d_model),
			nn.GELU(),
			nn.Tanh(),
		)

		# ===================== BODY MODULE =====================
		# Transformer encoder layers
		self.body = nn.ModuleDict()
		
		encoder_layer = nn.TransformerEncoderLayer(
			d_model=d_model, 
			nhead=nheads, 
			dropout=dropout
		)
		self.body['transformer_encoder'] = nn.TransformerEncoder(
			encoder_layer, 
			num_layers=layers
		)
		
		if self.residual:
			self.body['dmodel2input'] = nn.Sequential(
				nn.Linear(d_model, d_model),
				nn.GELU(),
				nn.Linear(d_model, d_model),
			)

		# ===================== HEAD MODULE =====================
		# Geometry prediction heads
		self.head = nn.ModuleDict()
		
		# Check if CNN decoder should be used
		use_cnn_decoder = kwargs.get('use_cnn_decoder', False)
		
		if use_cnn_decoder:
			# Prenorm for CNN decoders
			self.head['prenorm'] = nn.LayerNorm(d_model, eps=1e-6)
		
		# Rotation and translation are predicted by separate heads and then
		# reassembled into the legacy rt_pred=[quat(4), trans(3)] output.
		if output_rt:
			if not isinstance(RTdecoder_hidden, list):
				RTdecoder_hidden = [RTdecoder_hidden, RTdecoder_hidden]
			if rotationdecoder_hidden is None:
				rotationdecoder_hidden = RTdecoder_hidden
			if not isinstance(rotationdecoder_hidden, list):
				rotationdecoder_hidden = [rotationdecoder_hidden, rotationdecoder_hidden]
			trans_h2 = RTdecoder_hidden[2] if len(RTdecoder_hidden) > 2 else RTdecoder_hidden[1]
			rot_h2 = rotationdecoder_hidden[2] if len(rotationdecoder_hidden) > 2 else rotationdecoder_hidden[1]
			
			if use_cnn_decoder:
				self.head['quat_cnn'] = nn.Sequential(
					nn.Conv1d(d_model, rotationdecoder_hidden[0], kernel_size=3, padding=1),
					nn.GELU(),
					nn.Conv1d(rotationdecoder_hidden[0], rotationdecoder_hidden[1], kernel_size=3, padding=1),
					nn.GELU(),
					nn.Conv1d(rotationdecoder_hidden[1], rot_h2, kernel_size=3, padding=1),
					nn.GELU(),
					nn.Conv1d(rot_h2, 4, kernel_size=1),
				)
				self.head['trans_cnn'] = nn.Sequential(
					nn.Conv1d(d_model, RTdecoder_hidden[0], kernel_size=3, padding=1),
					nn.GELU(),
					nn.Conv1d(RTdecoder_hidden[0], RTdecoder_hidden[1], kernel_size=3, padding=1),
					nn.GELU(),
					nn.Conv1d(RTdecoder_hidden[1], trans_h2, kernel_size=3, padding=1),
					nn.GELU(),
					nn.Conv1d(trans_h2, 3, kernel_size=1),
				)
			else:
				self.head['quat_head'] = nn.Sequential(
					nn.LayerNorm(d_model, eps=1e-6),
					nn.Linear(d_model, rotationdecoder_hidden[0]),
					nn.GELU(),
					nn.Linear(rotationdecoder_hidden[0], rotationdecoder_hidden[1]),
					nn.GELU(),
					nn.Linear(rotationdecoder_hidden[1], rot_h2),
					nn.GELU(),
					nn.Linear(rot_h2, 4),
				)
				self.head['trans_head'] = nn.Sequential(
					nn.LayerNorm(d_model, eps=1e-6),
					nn.Linear(d_model, RTdecoder_hidden[0]),
					nn.GELU(),
					nn.Linear(RTdecoder_hidden[0], RTdecoder_hidden[1]),
					nn.GELU(),
					nn.Linear(RTdecoder_hidden[1], trans_h2),
					nn.GELU(),
					nn.Linear(trans_h2, 3),
				)

		# CA step prediction head. This is intentionally separate from the RT
		# translation head so local chain-step supervision does not compete with
		# frame-origin/orientation losses.
		if output_ca_steps:
			if castepdecoder_hidden is None:
				castepdecoder_hidden = RTdecoder_hidden
			if not isinstance(castepdecoder_hidden, list):
				castepdecoder_hidden = [castepdecoder_hidden, castepdecoder_hidden]
			ca_h2 = castepdecoder_hidden[2] if len(castepdecoder_hidden) > 2 else castepdecoder_hidden[1]

			if use_cnn_decoder:
				self.head['ca_step_cnn'] = nn.Sequential(
					nn.Conv1d(d_model, castepdecoder_hidden[0], kernel_size=3, padding=1),
					nn.GELU(),
					nn.Conv1d(castepdecoder_hidden[0], castepdecoder_hidden[1], kernel_size=3, padding=1),
					nn.GELU(),
					nn.Conv1d(castepdecoder_hidden[1], ca_h2, kernel_size=3, padding=1),
					nn.GELU(),
					nn.Conv1d(ca_h2, 3, kernel_size=1),
				)
			else:
				self.head['ca_step_head'] = nn.Sequential(
					nn.LayerNorm(d_model, eps=1e-6),
					nn.Linear(d_model, castepdecoder_hidden[0]),
					nn.GELU(),
					nn.Linear(castepdecoder_hidden[0], castepdecoder_hidden[1]),
					nn.GELU(),
					nn.Linear(castepdecoder_hidden[1], ca_h2),
					nn.GELU(),
					nn.Linear(ca_h2, 3),
				)
		
		# Secondary structure prediction head (3-class: helix, sheet, coil)
		if output_ss:
			if not isinstance(ssdecoder_hidden, list):
				ssdecoder_hidden = [ssdecoder_hidden, ssdecoder_hidden]
			
			if use_cnn_decoder:
				self.head['ss_cnn'] = nn.Sequential(
					nn.Conv1d(d_model, ssdecoder_hidden[0], kernel_size=3, padding=1),
					nn.GELU(),
					nn.Conv1d(ssdecoder_hidden[0], ssdecoder_hidden[1], kernel_size=3, padding=1),
					nn.GELU(),
					nn.Conv1d(ssdecoder_hidden[1], ssdecoder_hidden[2] if len(ssdecoder_hidden) > 2 else ssdecoder_hidden[1], kernel_size=3, padding=1),
					nn.GELU(),
					nn.Conv1d(ssdecoder_hidden[2] if len(ssdecoder_hidden) > 2 else ssdecoder_hidden[1], 3, kernel_size=1),
					#nn.LogSoftmax(dim=-1)

				)
			else:
				self.head['ss_head'] = nn.Sequential(
					nn.LayerNorm(d_model, eps=1e-6),
					nn.Linear(d_model, ssdecoder_hidden[0]),
					nn.GELU(),
					nn.Linear(ssdecoder_hidden[0], ssdecoder_hidden[1]),
					nn.GELU(),
					nn.Linear(ssdecoder_hidden[1], ssdecoder_hidden[2] if len(ssdecoder_hidden) > 2 else ssdecoder_hidden[1]),
					nn.GELU(),
					nn.Linear(ssdecoder_hidden[2] if len(ssdecoder_hidden) > 2 else ssdecoder_hidden[1], 3),
					#nn.LogSoftmax(dim=-1)
				)
		
		# Bond angles prediction head (phi, psi, omega)
		if output_angles:
			if not isinstance(anglesdecoder_hidden, list):
				anglesdecoder_hidden = [anglesdecoder_hidden, anglesdecoder_hidden]
			
			if use_cnn_decoder:
				self.head['angles_cnn'] = nn.Sequential(
					nn.Conv1d(d_model, anglesdecoder_hidden[0], kernel_size=3, padding=1),
					nn.GELU(),
					nn.Conv1d(anglesdecoder_hidden[0], anglesdecoder_hidden[1], kernel_size=3, padding=1),
					nn.GELU(),
					nn.Conv1d(anglesdecoder_hidden[1], anglesdecoder_hidden[2] if len(anglesdecoder_hidden) > 2 else anglesdecoder_hidden[1], kernel_size=3, padding=1),
					nn.GELU(),
					nn.Conv1d(anglesdecoder_hidden[2] if len(anglesdecoder_hidden) > 2 else anglesdecoder_hidden[1], 6, kernel_size=1)
				)
			else:
				self.head['angles_head'] = nn.Sequential(
					nn.Linear(d_model, anglesdecoder_hidden[0]),
					nn.GELU(),
					nn.Linear(anglesdecoder_hidden[0], anglesdecoder_hidden[1]),
					nn.GELU(),
					nn.Linear(anglesdecoder_hidden[1], anglesdecoder_hidden[2] if len(anglesdecoder_hidden) > 2 else anglesdecoder_hidden[1]),
					nn.GELU(),
					nn.Linear(anglesdecoder_hidden[2] if len(anglesdecoder_hidden) > 2 else anglesdecoder_hidden[1], 6)
				)

		# Distogram head: pairwise distance-bin logits from the transformer
		# encoder output. Kept separate from any contact head on purpose; the
		# head emits raw logits because supervision is cross-entropy.
		if self.output_edge_logits:
			disto_hidden = self._distogram_hidden
			if disto_hidden is None:
				disto_hidden = anglesdecoder_hidden
			if not isinstance(disto_hidden, list):
				disto_hidden = [disto_hidden, disto_hidden]
			disto_hidden = [int(h) for h in disto_hidden[:2]]
			self.head['edge_logits_mlp'] = nn.Sequential(
				nn.LayerNorm(2 * d_model, eps=1e-6),
				nn.Linear(2 * d_model, disto_hidden[0]),
				nn.GELU(),
				nn.Linear(disto_hidden[0], disto_hidden[1]),
				nn.GELU(),
				nn.Linear(disto_hidden[1], self.distogram_bins)
			)

		# Burial / torsion heads: per-residue classification and regression on
		# the transformer encoder output. Hidden sizes mirror the distogram
		# head (first two entries of anglesdecoder_hidden).
		burial_torsion_hidden = self._distogram_hidden
		if burial_torsion_hidden is None:
			burial_torsion_hidden = anglesdecoder_hidden
		if not isinstance(burial_torsion_hidden, list):
			burial_torsion_hidden = [burial_torsion_hidden, burial_torsion_hidden]
		burial_torsion_hidden = [int(h) for h in burial_torsion_hidden[:2]]

		if self.output_burial:
			self.head['burial_head'] = nn.Sequential(
				nn.LayerNorm(d_model, eps=1e-6),
				nn.Linear(d_model, burial_torsion_hidden[0]),
				nn.GELU(),
				nn.Linear(burial_torsion_hidden[0], burial_torsion_hidden[1]),
				nn.GELU(),
				nn.Linear(burial_torsion_hidden[1], self.burial_bins)
			)

		if self.output_torsion_bins:
			self.head['torsion_bin_head'] = nn.Sequential(
				nn.LayerNorm(d_model, eps=1e-6),
				nn.Linear(d_model, burial_torsion_hidden[0]),
				nn.GELU(),
				nn.Linear(burial_torsion_hidden[0], burial_torsion_hidden[1]),
				nn.GELU(),
				nn.Linear(burial_torsion_hidden[1], self.torsion_bins)
			)

		if self.output_torsion_angle:
			self.head['torsion_angle_head'] = nn.Sequential(
				nn.LayerNorm(d_model, eps=1e-6),
				nn.Linear(d_model, burial_torsion_hidden[0]),
				nn.GELU(),
				nn.Linear(burial_torsion_hidden[0], burial_torsion_hidden[1]),
				nn.GELU(),
				nn.Linear(burial_torsion_hidden[1], 1)
			)

		# CNN-based AA head: Conv1d sequence stack (kernel 3, same convention as
		# CNN_AA_Decoder.aa_cnn), applied per chain by `aa_logits_from_z`.
		if self.output_aa:
			aa_hidden = self._aa_hidden
			if aa_hidden is None:
				aa_hidden = anglesdecoder_hidden
			if not isinstance(aa_hidden, list):
				aa_hidden = [aa_hidden, aa_hidden]
			aa_hidden = [int(h) for h in aa_hidden[:2]]
			self.head['aa_prenorm'] = nn.LayerNorm(d_model, eps=1e-6)
			self.head['aa_cnn'] = nn.Sequential(
				nn.Conv1d(d_model, aa_hidden[0], kernel_size=3, padding=1),
				nn.GELU(),
				nn.Conv1d(aa_hidden[0], aa_hidden[1], kernel_size=3, padding=1),
				nn.GELU(),
				nn.Conv1d(aa_hidden[1], self.aa_num_classes, kernel_size=1)
			)

	def aa_logits_from_z(self, z, batch=None):
		"""CNN-based amino-acid logits for per-residue embeddings.

		Args:
			z: per-residue transformer encoder embeddings, shape [N, d_model].
			batch: optional per-residue graph index [N]; Conv1d is applied per
				chain so residues never see neighbors across chain boundaries.
		Returns:
			logits, shape [N, aa_num_classes].
		"""
		head = self.head['aa_cnn'] if hasattr(self, 'head') and 'aa_cnn' in self.head else None
		if head is None:
			raise RuntimeError(
				'Transformer_Geometry_Decoder has no CNN AA head; '
				'construct it with output_aa=True.'
			)
		if z.ndim != 2 or z.shape[0] < 1:
			raise ValueError(f'Expected per-residue embeddings [N,D]; got {tuple(z.shape)}')
		z = self.head['aa_prenorm'](z)
		if batch is None:
			x_cnn = z.transpose(0, 1).unsqueeze(0)
			return head(x_cnn).permute(2, 0, 1).squeeze(1)
		aa_list = []
		for i in torch.unique(batch, sorted=True):
			z_seq = z[batch == i]
			x_cnn = z_seq.transpose(0, 1).unsqueeze(0)
			aa_list.append(head(x_cnn).permute(2, 0, 1).squeeze(1))
		return torch.cat(aa_list, dim=0)

	def pair_edge_logits(self, z, pair_index):
		"""Symmetrized distogram logits for residue pairs.

		Args:
			z: per-residue transformer encoder embeddings, shape [N, d_model].
			pair_index: residue pairs, shape [2, P] with global row indices.
		Returns:
			logits, shape [P, distogram_bins]. Distances are symmetric in
			(i, j), so both pair orderings are scored and averaged.
		"""
		head = self.head['edge_logits_mlp'] if hasattr(self, 'head') and 'edge_logits_mlp' in self.head else None
		if head is None:
			raise RuntimeError(
				'Transformer_Geometry_Decoder has no distogram head; '
				'construct it with output_edge_logits=True.'
			)
		if z.ndim != 2 or z.shape[0] < 1:
			raise ValueError(f'Expected per-residue embeddings [N,D]; got {tuple(z.shape)}')
		if pair_index.ndim != 2 or pair_index.shape[0] != 2 or pair_index.shape[1] == 0:
			raise ValueError(f'Expected residue pairs [2,P]; got {tuple(pair_index.shape)}')
		if int(pair_index.min()) < 0 or int(pair_index.max()) >= int(z.shape[0]):
			raise ValueError('Pair indices outside the residue range')
		logits = head(torch.cat([z[pair_index[0]], z[pair_index[1]]], dim=-1))
		logits = logits + head(torch.cat([z[pair_index[1]], z[pair_index[0]]], dim=-1))
		return logits / 2

	def forward(self, data, contact_pred_index=None, **kwargs):
		x = data.x_dict['res']
		
		# ===================== INPUT PROCESSING =====================
		if self.concat_positions:
			x = torch.cat([x, data['positions'].x], dim=1)
		if self.learn_positions:
			pos_enc = self.input['position_mlp'](data['positions'].x)
			x = torch.cat([x, pos_enc], dim=1)
		
		x = self.input['dropout'](x)
		x = self.input['proj'](x)
		
		# ===================== BODY PROCESSING =====================
		# Transformer expects (seq_len, batch, d_model)
		batch = data['res'].batch if hasattr(data['res'], 'batch') else None
		
		if batch is not None:
			# Find the number of graphs in the batch
			num_graphs = batch.max().item() + 1
			# Split x into a list of tensors, one per graph
			x_split = [x[batch == i] for i in range(num_graphs)]
			# Pad sequences to the same length
			max_len = max([xi.shape[0] for xi in x_split])
			padded = []
			key_padding_mask = []
			for xi in x_split:
				orig_len = xi.shape[0]
				pad_len = max_len - xi.shape[0]
				if pad_len > 0:
					xi = torch.cat([xi, torch.zeros(pad_len, xi.shape[1], device=xi.device, dtype=xi.dtype)], dim=0)
				padded.append(xi)
				mask = torch.ones(max_len, dtype=torch.bool, device=xi.device)
				mask[:orig_len] = False
				key_padding_mask.append(mask)
			x = torch.stack(padded, dim=1)  # (seq_len, batch, d_model)
			key_padding_mask = torch.stack(key_padding_mask, dim=0)  # (batch, seq_len)
		else:
			x = x.unsqueeze(1)  # (seq_len, 1, d_model)
			key_padding_mask = None
		
		# Apply transformer
		x = self.body['transformer_encoder'](x, src_key_padding_mask=key_padding_mask)  # (seq_len, batch, d_model)
		
		# Apply residual connection
		if self.residual and 'dmodel2input' in self.body:
			x = x + self.body['dmodel2input'](x)
		
		# Apply normalization
		if self.normalize:
			x = F.normalize(x, p=2, dim=-1)
		
		# ===================== HEAD PROCESSING =====================
		rt_pred = None
		quat_pred = None
		trans_pred = None
		ca_step_pred = None
		ss_pred = None
		angles = None
		use_cnn = 'prenorm' in self.head
		
		if batch is not None:
			quat_list = []
			trans_list = []
			ca_step_list = []
			ss_list = []
			angles_list = []
			z_list = []
			
			for i, xi in enumerate(x.split(1, dim=1)):  # xi: (seq_len, 1, d_model)
				seq_len = (batch == i).sum().item()
				xi_nodes = xi[:seq_len, 0]  # (seq_len, d_model)
				z_list.append(xi_nodes)
				
				if use_cnn:
					xi_norm = self.head['prenorm'](xi_nodes)  # (seq_len, d_model)
					xi_cnn = xi_norm.permute(1, 0).unsqueeze(0)  # (1, d_model, seq_len)
					
					if self.output_rt and 'quat_cnn' in self.head and 'trans_cnn' in self.head:
						quat_out = self.head['quat_cnn'](xi_cnn)
						trans_out = self.head['trans_cnn'](xi_cnn)
						quat_list.append(quat_out.permute(2, 0, 1).squeeze(1))
						trans_list.append(trans_out.permute(2, 0, 1).squeeze(1))
					
					if self.output_ca_steps and 'ca_step_cnn' in self.head:
						ca_step_out = self.head['ca_step_cnn'](xi_cnn)
						ca_step_list.append(ca_step_out.permute(2, 0, 1).squeeze(1))
					
					if self.output_ss and 'ss_cnn' in self.head:
						ss_out = self.head['ss_cnn'](xi_cnn)
						ss_list.append(ss_out.permute(2, 0, 1).squeeze(1))
					
					if self.output_angles and 'angles_cnn' in self.head:
						angles_out = self.head['angles_cnn'](xi_cnn)
						angles_out = angles_out.permute(2, 0, 1).squeeze(1)
						angles_list.append(_sincos_logits_to_angles(angles_out))
				else:
					xi = xi_nodes
					
					if self.output_rt and 'quat_head' in self.head and 'trans_head' in self.head:
						quat_list.append(self.head['quat_head'](xi))
						trans_list.append(self.head['trans_head'](xi))
					
					if self.output_ca_steps and 'ca_step_head' in self.head:
						ca_step_list.append(self.head['ca_step_head'](xi))
					
					if self.output_ss and 'ss_head' in self.head:
						ss_list.append(self.head['ss_head'](xi))
					
					if self.output_angles and 'angles_head' in self.head:
						angles_list.append(_sincos_logits_to_angles(self.head['angles_head'](xi)))
			
			if quat_list and trans_list:
				quat_pred = torch.cat(quat_list, dim=0)
				trans_pred = torch.cat(trans_list, dim=0)
			if ca_step_list:
				ca_step_pred = torch.cat(ca_step_list, dim=0)
			if ss_list:
				ss_pred = torch.cat(ss_list, dim=0)
			if angles_list:
				angles = torch.cat(angles_list, dim=0)
			z_out = torch.cat(z_list, dim=0) if z_list else None
		else:
			if use_cnn:
				x_norm = self.head['prenorm'](x.squeeze(1))  # (seq_len, d_model)
				x_cnn = x_norm.permute(1, 0).unsqueeze(0)  # (1, d_model, seq_len)
				
				if self.output_rt and 'quat_cnn' in self.head and 'trans_cnn' in self.head:
					quat_pred = self.head['quat_cnn'](x_cnn)
					quat_pred = quat_pred.permute(2, 0, 1).squeeze(1)
					trans_pred = self.head['trans_cnn'](x_cnn)
					trans_pred = trans_pred.permute(2, 0, 1).squeeze(1)
				
				if self.output_ca_steps and 'ca_step_cnn' in self.head:
					ca_step_pred = self.head['ca_step_cnn'](x_cnn)
					ca_step_pred = ca_step_pred.permute(2, 0, 1).squeeze(1)
				
				if self.output_ss and 'ss_cnn' in self.head:
					ss_pred = self.head['ss_cnn'](x_cnn)
					ss_pred = ss_pred.permute(2, 0, 1).squeeze(1)
				
				if self.output_angles and 'angles_cnn' in self.head:
					angles = self.head['angles_cnn'](x_cnn)
					angles = angles.permute(2, 0, 1).squeeze(1)
					angles = _sincos_logits_to_angles(angles)
			else:
				x = x.squeeze(1)  # (seq_len, d_model)
				
				if self.output_rt and 'quat_head' in self.head and 'trans_head' in self.head:
					quat_pred = self.head['quat_head'](x)
					trans_pred = self.head['trans_head'](x)
				
				if self.output_ca_steps and 'ca_step_head' in self.head:
					ca_step_pred = self.head['ca_step_head'](x)
				
				if self.output_ss and 'ss_head' in self.head:
					ss_pred = self.head['ss_head'](x)
				
				if self.output_angles and 'angles_head' in self.head:
					angles = _sincos_logits_to_angles(self.head['angles_head'](x))
			z_out = x.squeeze(1)
		
		if quat_pred is not None and trans_pred is not None:
			quat = torch.tanh(quat_pred)
			trans = torch.tanh(trans_pred) * 20.0
			rt_pred = torch.cat([quat, trans], dim=-1)
		if ca_step_pred is not None:
			ca_step_pred = torch.tanh(ca_step_pred) * 20.0
		frame_outputs = _frame_outputs_from_rt_pred(rt_pred)

		# Distogram logits for residue pairs, when pairs are supplied and the
		# decoupled distogram head is enabled.
		edge_logits = None
		if contact_pred_index is not None and z_out is not None and 'edge_logits_mlp' in self.head:
			edge_logits = self.pair_edge_logits(z_out, contact_pred_index)

		# Per-residue burial / torsion outputs from the transformer encoder
		# output (None when the corresponding head is disabled).
		burial_logits = None
		torsion_bin_logits = None
		torsion_angle_pred = None
		if z_out is not None:
			if self.output_burial and 'burial_head' in self.head:
				burial_logits = self.head['burial_head'](z_out)
			if self.output_torsion_bins and 'torsion_bin_head' in self.head:
				torsion_bin_logits = self.head['torsion_bin_head'](z_out)
			if self.output_torsion_angle and 'torsion_angle_head' in self.head:
				torsion_angle_pred = self.head['torsion_angle_head'](z_out).squeeze(-1)

		# CNN-based amino-acid logits (None when the head is disabled). Keyed
		# 'aa' so trainer-side AA-identity consumers pick it up unchanged.
		aa = None
		if self.output_aa and z_out is not None and 'aa_cnn' in self.head:
			aa = self.aa_logits_from_z(z_out, batch)

		return {
			'quat_pred': frame_outputs['quat_pred'],
			'quat_unit_pred': frame_outputs['quat_unit_pred'],
			'trans_pred': frame_outputs['trans_pred'],
			'trans_local_pred': frame_outputs['trans_local_pred'],
			'ca_step_pred': ca_step_pred,
			'rotmat_pred': frame_outputs['rotmat_pred'],
			'local_frames_pred': frame_outputs['local_frames_pred'],
			'rt_pred': rt_pred,
			'ss_pred': ss_pred,
			'angles': angles,
			'z': z_out,
			'edge_logits': edge_logits,
			'burial_logits': burial_logits,
			'torsion_bin_logits': torsion_bin_logits,
			'torsion_angle_pred': torsion_angle_pred,
			'aa': aa,
		}

class AttentionPooling(nn.Module):
	def __init__(self, embedding_dim, hidden_dim):
		super(AttentionPooling, self).__init__()
		self.fc = nn.Linear(embedding_dim, hidden_dim)
		self.attention = nn.Linear(hidden_dim, 1)

	def forward(self, token_embeddings, mask=None):
		scores = torch.tanh(self.fc(token_embeddings))
		scores = self.attention(scores).squeeze(-1)
		if mask is not None:
			scores = scores.masked_fill(mask == 0, float('-inf'))
		attn_weights = F.softmax(scores, dim=-1)
		pooled_embedding = torch.sum(token_embeddings * attn_weights.unsqueeze(-1), dim=0)
		
		return pooled_embedding

class Transformer_Foldx_Decoder(torch.nn.Module):
	def __init__(
		self,
		input_dim=10,
		foldx_dim=23,
		concat_positions=True,
		d_model=128,
		nhead=8,
		num_layers=2,
		foldx_hidden=[128, 64, 32],
		attn_hidden=64,
		dropout=0.01,
		normalize=True,
		residual=True,
	):
		super(Transformer_Foldx_Decoder, self).__init__()
		L.seed_everything(42)

		self.concat_positions = concat_positions
		self.normalize = normalize
		self.residual = residual

		if concat_positions:
			input_dim = input_dim + 256

		self.input_proj = nn.Linear(input_dim, d_model)
		encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout)
		self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

		self.attn_pool = AttentionPooling(d_model, attn_hidden)

		self.lin = torch.nn.Sequential(
			torch.nn.Dropout(dropout),
			DynamicTanh(d_model, channels_last=True),
			torch.nn.Linear(d_model, foldx_hidden[0]),
			torch.nn.GELU(),
			torch.nn.Linear(foldx_hidden[0], foldx_hidden[1]),
			torch.nn.GELU(),
			torch.nn.Linear(foldx_hidden[1], foldx_hidden[2]),
			torch.nn.GELU(),
			DynamicTanh(foldx_hidden[2], channels_last=True),
			torch.nn.Linear(foldx_hidden[2], foldx_dim)
		)

	def forward(self, data, **kwargs):
		x = data.x_dict['res']
		if self.concat_positions:
			x = torch.cat([x, data['positions'].x], dim=1)
		x = self.input_proj(x)
		x = self.transformer_encoder(x)
		# Attention pooling over all residues (tokens)
		pooled = self.attn_pool(x)
		if self.residual:
			# No residual connection here, as pooled is a single vector
			pass
		if self.normalize:
			pooled = F.normalize(pooled, p=2, dim=-1)
		foldx_out = self.lin(pooled)
		return { 'foldx_out' : foldx_out }


class CoarseCAStepDecoder(torch.nn.Module):
	"""Predict coarse CA coordinates by integrating local step vectors."""
	def __init__(
		self,
		in_channels={'res': 10},
		hidden_dim=128,
		layers=4,
		nheads=4,
		dropout=0.01,
		concat_positions=True,
		position_dim=256,
		step_hidden=None,
		ca_step_length=3.8,
		constrain_step_length=True,
		output_angles=False,
		angles_hidden=None,
		**kwargs
	):
		super().__init__()
		del kwargs

		self.concat_positions = concat_positions
		self.position_dim = position_dim
		self.ca_step_length = float(ca_step_length)
		self.constrain_step_length = bool(constrain_step_length)
		self.output_angles = bool(output_angles)

		input_dim = in_channels['res'] + (position_dim if concat_positions else 0)
		self.input = nn.Sequential(
			nn.Dropout(dropout),
			nn.Linear(input_dim, hidden_dim),
			nn.GELU(),
			nn.LayerNorm(hidden_dim, eps=1e-6),
		)

		enc_layer = nn.TransformerEncoderLayer(
			d_model=hidden_dim,
			nhead=nheads,
			dim_feedforward=hidden_dim * 4,
			dropout=dropout,
			activation='gelu',
			batch_first=True,
			norm_first=True,
		)
		self.body = nn.TransformerEncoder(enc_layer, num_layers=layers)

		if step_hidden is None:
			step_hidden = hidden_dim
		self.step_head = nn.Sequential(
			nn.Linear(hidden_dim, step_hidden),
			nn.GELU(),
			nn.Linear(step_hidden, 3),
		)

		if self.output_angles:
			if angles_hidden is None:
				angles_hidden = step_hidden
			self.angle_head = nn.Sequential(
				nn.Linear(hidden_dim, angles_hidden),
				nn.GELU(),
				nn.Linear(angles_hidden, 6),
			)
		else:
			self.angle_head = None

	def _pack_by_batch(self, x, batch):
		if batch is None:
			idx = torch.arange(x.shape[0], device=x.device)
			mask = torch.ones((1, x.shape[0]), dtype=torch.bool, device=x.device)
			return x.unsqueeze(0), mask, [idx]

		num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
		idx_by_graph = [torch.where(batch == i)[0] for i in range(num_graphs)]
		max_len = max((idx.numel() for idx in idx_by_graph), default=0)
		padded = torch.zeros((num_graphs, max_len, x.shape[-1]), dtype=x.dtype, device=x.device)
		mask = torch.zeros((num_graphs, max_len), dtype=torch.bool, device=x.device)
		for i, idx in enumerate(idx_by_graph):
			if idx.numel() == 0:
				continue
			padded[i, :idx.numel()] = x[idx]
			mask[i, :idx.numel()] = True
		return padded, mask, idx_by_graph

	def _unpack_by_batch(self, x_padded, idx_by_graph, n_nodes):
		if len(idx_by_graph) == 1 and idx_by_graph[0].numel() == n_nodes:
			return x_padded[0, :n_nodes]
		out = torch.zeros((n_nodes, x_padded.shape[-1]), dtype=x_padded.dtype, device=x_padded.device)
		for i, idx in enumerate(idx_by_graph):
			if idx.numel() == 0:
				continue
			out[idx] = x_padded[i, :idx.numel()]
		return out

	def forward(self, data, contact_pred_index=None, **kwargs):
		del contact_pred_index, kwargs
		x = data.x_dict['res']
		if self.concat_positions:
			if 'positions' not in data.node_types or not hasattr(data['positions'], 'x'):
				raise RuntimeError('CoarseCAStepDecoder with concat_positions=True requires data["positions"].x')
			x = torch.cat([x, data['positions'].x], dim=-1)

		batch = data['res'].batch if hasattr(data['res'], 'batch') and data['res'].batch is not None else None
		x = self.input(x)
		x_padded, mask, idx_by_graph = self._pack_by_batch(x, batch)
		z_padded = self.body(x_padded, src_key_padding_mask=~mask)
		z = self._unpack_by_batch(z_padded, idx_by_graph, x.shape[0])

		raw_steps = self.step_head(z)
		if self.constrain_step_length:
			directions = F.normalize(raw_steps, p=2, dim=-1, eps=EPS)
			ca_steps = directions * self.ca_step_length
		else:
			ca_steps = raw_steps

		ca_steps = ca_steps.clone()
		if batch is None:
			if ca_steps.shape[0] > 0:
				ca_steps[0] = 0.0
		else:
			for b in torch.unique(batch, sorted=True):
				idx = torch.where(batch == b)[0]
				if idx.numel() > 0:
					ca_steps[idx[0]] = 0.0

		ca_coords = integrate_ca_steps(ca_steps, batch_idx=batch)
		angles = _sincos_logits_to_angles(self.angle_head(z)) if self.angle_head is not None else None

		return {
			'ca_steps_pred': ca_steps,
			'ca_coords_pred': ca_coords,
			'coords_pred': ca_coords,
			'trans_coords_pred': ca_coords,
			'angles': angles,
			'z': z,
		}



def save_model(model, optimizer, epoch, file_path):
	"""
	Save the model's state dictionary, optimizer's state dictionary, and other metadata to a file.

	Args:
		model (torch.nn.Module): The model to save.
		optimizer (torch.optim.Optimizer): The optimizer used for training.
		epoch (int): The current epoch number.
		file_path (str): The file path to save the model to.
	"""
	torch.save({
		'epoch': epoch,
		'model_state_dict': model.state_dict(),
		'optimizer_state_dict': optimizer.state_dict(),
		'model_class': model.__class__.__name__,
		'model_args': model.args,
		'model_kwargs': model.kwargs,
	}, file_path)


def load_model(file_path):
	"""
	Load the model's state dictionary, optimizer's state dictionary, and other metadata from a file.

	Args:
		file_path (str): The file path to load the model from.

	Returns:
		model (torch.nn.Module): The loaded model.
		optimizer (torch.optim.Optimizer): The loaded optimizer.
		epoch (int): The epoch number to resume training from.
	"""
	checkpoint = torch.load(file_path)

	# Dynamically import the module containing the model class
	model_module = importlib.import_module(__name__)

	# Instantiate the model with the saved arguments
	model_class = getattr(model_module, checkpoint['model_class'])
	model = model_class(*checkpoint['model_args'], **checkpoint['model_kwargs'])

	# Load the saved state dictionary into the model
	model.load_state_dict(checkpoint['model_state_dict'])

	# Assuming the optimizer is Adam, you can modify this to match your optimizer
	optimizer = torch.optim.Adam(model.parameters())
	optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

	epoch = checkpoint['epoch']

	return model, optimizer, epoch

class MultiMonoDecoder(torch.nn.Module):
	"""
	A decoder that combines several mono decoders (e.g., sequence, contacts) and calls them in the forward pass.
	Pass a list of tasks (e.g., ['sequence', 'contacts']) and their configs to __init__.
	"""
	def __init__(self,  configs):
		super().__init__()
		self.decoders = torch.nn.ModuleDict()
		self.configs = configs
		#initialize decoders based on configs
		for task in configs.keys():
			if task == 'sequence':
				self.decoders['sequence'] = HeteroGAE_AA_Decoder(**configs['sequence'])
			elif task == 'sequence_transformer':
				self.decoders['sequence_transformer'] = Transformer_AA_Decoder(**configs['sequence_transformer'])
			elif task == 'sequence_cnn':
				self.decoders['sequence_cnn'] = CNN_AA_Decoder(**configs['sequence_cnn'])
			elif task == 'contacts':
				self.decoders['contacts'] = HeteroGAE_geo_Decoder(**configs['contacts'])
			elif task == 'foldx':
				self.decoders['foldx'] = HeteroGAE_geo_Decoder(**configs['foldx'])
			elif task == 'pinn':
				#throw an error if pinn decoder is not implemented
				raise NotImplementedError("PINN decoder is not implemented yet.")
			elif task == 'geometry_transformer':
				#throw an error if geometry_transformer decoder is not implemented
				self.decoders['geometry_transformer'] = Transformer_Geometry_Decoder(**configs['geometry_transformer'])
			elif task == 'geometry_cnn':
				self.decoders['geometry_cnn'] = CNN_geo_Decoder(**configs['geometry_cnn'])
			elif task == 'quaternion_geometry':
				self.decoders['quaternion_geometry'] = Quaternion_Coarse_Geometry_Decoder(**configs['quaternion_geometry'])
			elif task == 'coarse_ca':
				self.decoders['coarse_ca'] = CoarseCAStepDecoder(**configs['coarse_ca'])
			else:
				raise ValueError(f"Unknown mono decoder task: {task}")
	def forward(self, data, contact_pred_index=None, **kwargs):
		results = {}
		for task, decoder in self.decoders.items():
			#if a decoder returns a value for a key that already exists in results that is none
			#and existing value is not none, keep the existing value
			#otherwise, update the results with the new value
			for key, value in decoder(data, contact_pred_index=contact_pred_index, **kwargs).items():
				if key in results and results[key] is not None and value is None:
					continue
				else:
					results[key] = value
		return results
	
	def decode_batch_with_contacts(self, z_batch, device, converter, encoder):
		"""
		Decode a batch with proper contact prediction.
		
		Args:
			z_batch: List of discrete embedding indices tensors
			device: PyTorch device
			converter: PDB2PyG converter
			encoder: Encoder instance (needed to convert indices to embeddings)
			
		Returns:
			List of dictionaries with batched predictions, one per input sequence
		"""
		from torch_geometric.data import Batch
		import numpy as np
		
		def get_backbone(naa):
			backbone_mat = np.zeros((naa, naa))
			backbone_rev_mat = np.zeros((naa, naa))
			np.fill_diagonal(backbone_mat[1:], 1)
			np.fill_diagonal(backbone_rev_mat[:, 1:], 1)
			return backbone_mat, backbone_rev_mat
		
		def sparse2pairs(sparsemat):
			found = scipy.sparse.find(sparsemat)
			return np.vstack([found[0], found[1]])
		
		self.eval()
		encoder.eval()
		
		# Create list of HeteroData objects
		data_list = []
		contact_indices_list = []
		offset = 0
		
		for seq_idx, z_discrete in enumerate(z_batch):
			# Convert discrete indices to embeddings
			z = encoder.vector_quantizer.embeddings(z_discrete.to(device))
			seq_len = z.shape[0]
			
			data = HeteroData()
			data['res'].x = z
			
			# Backbone
			backbone, backbone_rev = get_backbone(seq_len)
			backbone_sparse = scipy.sparse.csr_matrix(backbone)
			backbone_rev_sparse = scipy.sparse.csr_matrix(backbone_rev)
			
			data['res', 'backbone', 'res'].edge_index = torch.tensor(
				sparse2pairs(backbone_sparse), dtype=torch.long
			)
			data['res', 'backbonerev', 'res'].edge_index = torch.tensor(
				sparse2pairs(backbone_rev_sparse), dtype=torch.long
			)
			
			# Positional encoding
			pos_enc = converter.get_positional_encoding(seq_len, 256)
			data['positions'].x = torch.tensor(pos_enc, dtype=torch.float32)
			
			# Batch index
			data['res'].batch = torch.full((seq_len,), seq_idx, dtype=torch.long)
			
			# God nodes
			godnode_to_res = np.vstack([np.zeros(seq_len), np.arange(seq_len)])
			res_to_godnode = np.vstack([np.arange(seq_len), np.zeros(seq_len)])
			
			data['godnode'].x = torch.ones((1, 5), dtype=torch.float32)
			data['godnode4decoder'].x = torch.ones((1, 5), dtype=torch.float32)
			data['godnode4decoder', 'informs', 'res'].edge_index = torch.tensor(godnode_to_res, dtype=torch.long)
			data['res', 'informs', 'godnode4decoder'].edge_index = torch.tensor(res_to_godnode, dtype=torch.long)
			data['res', 'informs', 'godnode'].edge_index = torch.tensor(res_to_godnode, dtype=torch.long)
			
			# Create all-pairs contact indices for this sequence
			all_pairs = torch.tensor(
				[[i, j] for i in range(seq_len) for j in range(seq_len)],
				dtype=torch.long
			).T
			# Add offset for batching
			all_pairs += offset
			contact_indices_list.append(all_pairs)
			
			data_list.append(data)
			offset += seq_len
		
		# Batch everything
		batched_data = Batch.from_data_list(data_list).to(device)
		
		# Concatenate contact indices
		batched_contact_indices = torch.cat(contact_indices_list, dim=1).to(device)
		
		# Forward pass
		with torch.no_grad():
			out = self(batched_data, contact_pred_index=batched_contact_indices)
		
		# Split outputs by sequence
		batch_indices = batched_data['res'].batch
		results = []
		
		for seq_idx in range(len(z_batch)):
			mask = (batch_indices == seq_idx)
			seq_len = mask.sum().item()
			
			result = {}
			
			# Split amino acid predictions
			if 'aa' in out and out['aa'] is not None:
				result['aa'] = out['aa'][mask]
			
			# Split contact predictions - reshape from flattened all-pairs
			if 'edge_probs' in out and out['edge_probs'] is not None:
				# Calculate indices for this sequence in the concatenated tensor
				start_idx = sum(z_batch[i].shape[0]**2 for i in range(seq_idx))
				end_idx = start_idx + seq_len**2
				edge_probs = out['edge_probs'][start_idx:end_idx]
				result['edge_probs'] = edge_probs.reshape(seq_len, seq_len)
			
			# Split edge logits
			if 'edge_logits' in out and out['edge_logits'] is not None:
				start_idx = sum(z_batch[i].shape[0]**2 for i in range(seq_idx))
				end_idx = start_idx + seq_len**2
				edge_logits = out['edge_logits'][start_idx:end_idx]
				result['edge_logits'] = edge_logits.reshape(seq_len, seq_len, -1) if edge_logits.dim() > 1 else edge_logits.reshape(seq_len, seq_len)
			
			# Split other predictions
			if 'angles' in out and out['angles'] is not None:
				result['angles'] = out['angles'][mask]
			
			if 'ss_pred' in out and out['ss_pred'] is not None:
				result['ss_pred'] = out['ss_pred'][mask]
			
			results.append(result)
		
		return results
