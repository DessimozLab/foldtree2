"""Legacy ProDy-based graph conversion and HDF5 datasets.

Retained for historical notebooks/checkpoints. Current CLI PDB conversion uses
pdbgraphmk2; feature layouts from the two converters are not interchangeable.
"""
import warnings
import json
import time
import multiprocessing as mp
import torch_geometric
import h5py
from scipy import sparse
from copy import deepcopy
import pebble
import torch
import matplotlib.pyplot as plt
import os
import prody as pr
import scipy.sparse
import tqdm
from torch_geometric.data import Data, Dataset, HeteroData
import traceback
import numpy as np
import pandas as pd
from Bio import PDB
from Bio.PDB import PDBParser
import pydssp
from scipy.spatial.distance import cdist
from foldtree2.src.graphs.config_paths import resolve_aapropcsv_path
EPS = 1e-15
datadir = '../../datasets/foldtree2/'


## prody functions to load pdb and get interactions
def load_structure(pdb_path: str,
				   model_index: int = 0,
				   atomsel: str = 'protein and not altloc B-Z') -> pr.AtomGroup:
	res = pr.addMissingAtoms(pdb_path, method='openbabel')
	print(res)
	ag = pr.parsePDB(res)

	#ag.addMissingAtoms()
	atoms = ag.select('protein')
	return atoms

def get_interaction_object(ag: pr.AtomGroup ) -> pr.Interactions:
	interaction_obj = pr.Interactions()
	all_interactions = interaction_obj.calcProteinInteractions(ag)
	return all_interactions , interaction_obj

def interaction_matrix_energy(ag):
	return pr.Interactions.buildInteractionMatrixEnergy(ag)


#create a class for transforming pdb files to pyg 	
class PDB2PyG:
	def __init__(self , aapropcsv = None):
		self.aapropcsv = resolve_aapropcsv_path(aapropcsv)
		aaproperties = pd.read_csv(self.aapropcsv, header=0)
		colmap = {aaproperties.columns[i]:i for i in range(len(aaproperties.columns))}
		aaproperties.drop( [ 'description' , 'reference'  ], axis=1, inplace=True)
		onehot = pd.get_dummies(aaproperties.columns.unique())
		#turn true into 1 and false into 0
		onehot = onehot.astype(int)
		aaindex = { c:onehot[c].argmax() for c in onehot.columns}
		aaproperties = pd.concat([aaproperties, onehot ] , axis = 0 )
		aaproperties = aaproperties.T
		aaproperties[aaproperties.isna() == True] = 0
		self.aaproperties = aaproperties
		self.onehot = onehot
		self.colmap = colmap
		self.metadata = { 'edge_types': [ ('res','backbone', 'res') ,   ('res','contactPoints', 'res') , ('res','hbond', 'res') ] }
		#self.metadata = { 'edge_types': [  ('res','contactPoints', 'res') ] }
		self.aaindex = aaindex
		self.revmap_aa = {v:k for k,v in aaindex.items()}
		self.ssindex = {'N':0, 'CA':1 , 'C':2, 'O':3}
		self.ss_revmap = {v:k for k,v in self.ssindex.items()}
	@staticmethod
	def read_pdb(filename):
		#silence all warnings
		warnings.filterwarnings('ignore')
		with warnings.catch_warnings():        
			parser = PDB.PDBParser()
			structure = parser.get_structure(filename, filename)
			chains = [ c for c in structure.get_chains() if len(list(c.get_residues())) > 1]
			return chains

	#return the phi, psi, and omega angles for each residue in a chain
	def get_angles(self,chain):
		aa_dict = {
		'ALA': 'A',
		'ARG': 'R',
		'ASN': 'N',
		'ASP': 'D',
		'CYS': 'C',
		'GLN': 'Q',
		'GLU': 'E',
		'GLY': 'G',
		'HIS': 'H',
		'ILE': 'I',
		'LEU': 'L',
		'LYS': 'K',
		'MET': 'M',
		'PHE': 'F',
		'PRO': 'P',
		'SER': 'S',
		'THR': 'T',
		'TRP': 'W',
		'TYR': 'Y',
		'VAL': 'V'
		}

		phi_psi_angles = []
		chain = [ r for r in chain if PDB.is_aa(r)]
		#sliding window of 3 residues
		polypeptides = [ chain[i:i+3] for i in range(len(chain)) if len(chain[i:i+4]) >= 3]
		#translate to single letter code
		residue = chain[0]
		residue_id = residue.get_full_id()

		if residue.get_resname() in aa_dict:
			phi_psi_angles.append({
					"Chain": residue_id[2],
					"Residue_Number": residue_id[3][1],
					"Residue_Name": residue.get_resname(),
					#translate 3 letter to 1 letter code
					"single_letter_code": aa_dict[residue.get_resname()],
					"Phi_Angle": 0,
					"Psi_Angle": 0
				})


		for poly_index, poly in enumerate(polypeptides):
			
			phi = None
			psi = None
			omega = None

			if len(poly) >= 3:
				c_minus_1 = poly[len(poly) - 3]["C"].get_vector()
				n = poly[len(poly) - 2]["N"].get_vector()
				ca = poly[len(poly) - 2]["CA"].get_vector()
				c = poly[len(poly) - 2]["C"].get_vector()

				# Calculate phi angle
				phi = PDB.calc_dihedral(c_minus_1, n, ca, c)
				n = poly[len(poly) - 2]["N"].get_vector()
				ca = poly[len(poly) - 2]["CA"].get_vector()
				c = poly[len(poly) - 2]["C"].get_vector()
				n_plus_1 = poly[len(poly) - 1]["N"].get_vector()
				# Calculate psi angle
				psi = PDB.calc_dihedral(n, ca, c, n_plus_1)
				omega = PDB.calc_dihedral(ca, c, n_plus_1, poly[len(poly) - 1]["CA"].get_vector())

			residue = poly[0]
			residue_id = residue.get_full_id()
			if residue.get_resname() in aa_dict:
				phi_psi_angles.append({
					"Chain": residue_id[2],
					"Residue_Number": residue_id[3][1],
					"Residue_Name": residue.get_resname(),
					#translate 3 letter to 1 letter code
					"single_letter_code": aa_dict[residue.get_resname()],
					"Phi_Angle": phi,
					"Psi_Angle": psi,
					"Omega_Angle": omega
				})
		residue = chain[-1]
		residue_id = residue.get_full_id()
		if residue.get_resname() in aa_dict:
			phi_psi_angles.append({
					"Chain": residue_id[2],
					"Residue_Number": residue_id[3][1],
					"Residue_Name": residue.get_resname(),
					#translate 3 letter to 1 letter code
					"single_letter_code": aa_dict[residue.get_resname()],
					"Phi_Angle": 0,
					"Psi_Angle": 0,
					"Omega_Angle": 0
				})
		#transform phi and psi angles into a dataframe
		phi_psi_angles = pd.DataFrame(phi_psi_angles)
		assert len(phi_psi_angles) == len(chain)
		#transform the residue names into single letter code
		return phi_psi_angles    

	@staticmethod
	def get_contact_points(chain, distance=10):
		contact_mat = np.zeros((len(chain), len(chain)))
		for i,r1 in enumerate(chain):
			for j,r2 in enumerate(chain):
				if i< j:
					if 'CA' in r1 and 'CA' in r2:
						if r1['CA'] - r2['CA'] < distance:
							contact_mat[i,j] =  r1['CA'] - r2['CA']
		contact_mat = contact_mat + contact_mat.T
		return contact_mat

	@staticmethod
	def get_contact_points_complex(chain1, chain2, distance=10):
		contact_mat = np.zeros((len(chain1), len(chain2)))
		for i,r1 in enumerate(chain1):
			for j,r2 in enumerate(chain2):
				if 'CA' in r1 and 'CA' in r2:
					if r1['CA'] - r2['CA'] < distance:
						contact_mat[i,j] =  r1['CA'] - r2['CA']
		return contact_mat


	@staticmethod
	def get_closest(chain):
		contact_mat = np.zeros((len(chain), len(chain)))
		try:
			for i,r1 in enumerate(chain):
				for j,r2 in enumerate(chain):
					contact_mat[i,j] =  r1['CB'] - r2['CB']
		except:
			print('error')
			print( chain)
			raise 'pdb error'
		#go through each row and select min
		for r in contact_mat.shape[0]:
			contact_mat[r, :][ contact_mat[r, :] != np.amin(contact_mat)] =  0
		return contact_mat

	@staticmethod
	def get_backbone(chain = None , chainlen = None):
		if chainlen is not None:
			backbone_mat = np.zeros((chainlen, chainlen))
			backbone_rev_mat = np.zeros((chainlen, chainlen))
		elif chain is not None:
			backbone_mat = np.zeros((len(chain), len(chain)))
			backbone_rev_mat = np.zeros((len(chain), len(chain)))
		else:
			raise 'provide chain or chainlen'
		np.fill_diagonal(backbone_mat[1:], 1)
		np.fill_diagonal(backbone_rev_mat[:, 1:], 1)
		return backbone_mat, backbone_rev_mat

	@staticmethod
	def ret_hbonds(chain , verbose = False):
		#loop through all atoms in a structure
		#N,CA,C,O
		typeindex = {'N':0, 'CA':1 , 'C':2, 'O':3}
		#get the number of atoms in the chain
		#create a numpy array of zeros with the shape of (1, length, atoms, xyz)
		output = np.zeros((1, len(chain), len(typeindex), 3 ))
		for c, res in enumerate(chain):
			atoms = res.get_atoms()
			for at,atom in enumerate(atoms):
				if atom.get_name() in typeindex:
					output[ 0, c ,  typeindex[atom.get_name()] , : ]  = atom.get_coord()
		output = torch.tensor(output)
		if verbose:
			print(output.shape)
		with torch.device('cpu'):
			mat =  pydssp.get_hbond_map(output[0])
			ss = pydssp.assign(output[0], out_type='onehot')
		return mat , ss
	

	#add the amino acid properties to the angles dataframe
	#one hot encode the amino acid properties
	
	def add_aaproperties(self, angles , verbose = False):
		if verbose == True:
			print(self.aaproperties , angles )
		nodeprops = angles.merge(self.aaproperties, left_on='single_letter_code', right_index=True, how='left')
		nodeprops = nodeprops.replace(np.nan, 0)
		
		return nodeprops

	@staticmethod
	def get_plddt(chain):
		'''
		Extracts the plddt (in the beta factor column) of the first atom of each residue in a PDB file and returns a descriptive statistics object.
		Parameters:
			pdb_path (str): The path to the PDB file.'''
		
		lddt=[]
		for res in chain:
			for at in res.get_atoms():
				lddt.append(at.get_bfactor())
				break
		return np.array([lddt]).T

	def get_delta_g(monomer):
		#calculate the delta g of the fold
		#run foldx in subprocess
		cmd = f'foldx --command=Stability --pdb={monomer}'
		os.system(cmd)
		#parse the foldx output
		
		#delete output

		#get the delta g
		return delta_g

	@staticmethod
	def get_positional_encoding(seq_len, d_model):
		"""
		Generates a positional encoding matrix.
		
		Args:
		seq_len: int, the length of the sequence.
		d_model: int, the dimension of the embedding.
		
		Returns:
		numpy array of shape (seq_len, d_model) representing positional encodings.
		"""
		positional_encoding = np.zeros((seq_len, d_model))
		position = np.arange(0, seq_len).reshape(-1, 1)
		div_term = np.exp(np.arange(0, d_model, 2) * -(np.log(10.0) / d_model))
		
		positional_encoding[:, 0::2] = np.sin(position * div_term)
		positional_encoding[:, 1::2] = np.cos(position * div_term)
		
		return positional_encoding
	
	@staticmethod
	def get_sliding_window(seq_len, window = 2):
		"""
		Generates a sliding window matrix.

		"""
		adjacent = np.zeros((seq_len, seq_len))	
		for i in range(seq_len):
			for j in range(window):
				if i+j < seq_len:
					adjacent[i , i-j:i+j] = 1
		return adjacent
	
	@staticmethod
	def keep_corner_triangles(matrix, size=30 , verbose = False):
		"""
		Zero out all values in the matrix except for the lower/upper triangles
		in each of the four corners. The size of each triangle is given by `size`.
		"""
		mask = np.zeros_like(matrix, dtype=bool)
		n, m = matrix.shape

		# Top-left corner
		for i in range(size):
			for j in range(size):
				if i + j <= size - 1:
					mask[i, j] = True

		# Top-right corner
		for i in range(size):
			for j in range(m - size, m):
				if i <= (j - (m - size)):
					mask[i, j] = True

		# Bottom-left corner
		for i in range(n - size, n):
			for j in range(size):
				if (i - (n - size)) >= j:
					mask[i, j] = True

		# Bottom-right corner
		for i in range(n - size, n):
			for j in range(m - size, m):
				if (i - (n - size)) + (j - (m - size)) >= size - 1:
					mask[i, j] = True

		if verbose == True:
			#plot the mask 
			plt.figure(figsize=(10, 8))
			plt.imshow(mask, cmap='hot', interpolation='nearest')
			plt.colorbar()
			plt.title('Mask for Corner Triangles')
			plt.show()

		#store non-zero values in the mask
		values = matrix[mask]
		#expand to 2d 
		values = np.expand_dims(values, axis=0)
		result = np.zeros_like(matrix)
		result[mask] = matrix[mask]
		return result, values

	@staticmethod
	def corners2matrix(corners, size , cornersize =30):
		"""
		Take the corners of a matrix and return the full matrix
		"""
		n = int(np.sqrt(len(corners)))
		m = int(np.sqrt(len(corners)))
		matrix = np.zeros((n, m))
		for i in range(n):
			for j in range(m):
				if i+j <= size - 1:
					matrix[i, j] = corners[i+j]
				if i <= (j - (m - size)):
					matrix[i, j] = corners[i+j]
				if (i - (n - size)) >= j:
					matrix[i, j] = corners[i+j]
				if (i - (n - size)) + (j - (m - size)) >= size - 1:
					matrix[i, j] = corners[i+j]
		return matrix


	@staticmethod
	def pdb_chain_fft(pdb_path, chain_id = None, cutoff_1d=80, cutoff_2d=30):
		"""
		Compute 1D and 2D FFT of the distance matrix for a given PDB chain.
		Optionally apply frequency cutoffs for 1D and 2D FFTs.
		Returns:
			dict with keys:
				'fft_1d_real', 'fft_1d_imag', 'fft_2d_real', 'fft_2d_imag'
		"""
		parser = PDBParser(QUIET=True)
		structure = parser.get_structure('protein', pdb_path)
		ca_coords = []
		for model in structure:
			for chain in model:
				if chain.id == chain_id or chain_id is None:
					for residue in chain:
						if 'CA' in residue:
							ca_coords.append(residue['CA'].get_coord())
				break
			break
		ca_coords = np.array(ca_coords)
		if ca_coords.shape[0] == 0:
			raise ValueError(f"No CA atoms found in chain {chain_id}")

		dist_matrix = cdist(ca_coords, ca_coords)
		n = dist_matrix.shape[0]

		# 1D FFT (row-wise)
		fft_1d = np.fft.fft(dist_matrix, axis=1)
		#if smaller than cutoff_1d, pad with zeros
		if fft_1d.shape[1] < cutoff_1d:
			new = np.zeros((fft_1d.shape[0], cutoff_1d))
			new[:, :fft_1d.shape[1]] = fft_1d
			fft_1d = new
		else:
			fft_1d = fft_1d[:, :cutoff_1d]


		# 2D FFT
		fft_2d = np.fft.fft2(dist_matrix)
		#cut the corners
		mat, fft_2d = PDB2PyG.keep_corner_triangles(fft_2d, size=cutoff_2d)

		if fft_2d.shape[1] < 1300:
			new = np.zeros( ( 1, 1300 ) )
			new[: , :fft_2d.shape[1]] = fft_2d
			fft_2d = new
		else:
			fft_2d = fft_2d[:, :1300]

		#fft1r, fft1i , fft2r , fft2i = np.real(fft_1d), np.real(np.sqrt(np.imag(fft_1d)**2)), np.real(fft_2d), np.real(np.sqrt(np.imag(fft_2d)**2))
		#output the angle and magnitude
		fft_m = np.abs(fft_1d)
		fft_a = np.angle(fft_1d)
		fft2_m = np.abs(fft_2d)
		fft2_a = np.angle(fft_2d)
		
		#make sure the output is the same shape
		fft2_a = np.resize(fft2_a, fft2_m.shape)
		fft_a = np.resize(fft_a, fft_m.shape)

		return fft_m, fft_a, fft2_m , fft2_a

	@staticmethod
	def read_foldx_file(file = None , foldxdir = None , pdb = None):
		if not file and (not foldxdir or not pdb):
			raise 'provide a file, foldxdir or pdb'
		elif not file:
			file = f'{foldxdir}/{pdb}_0_ST.fxout'
		with open(file) as f:
			lines = f.read().split('\t')
			pdb = lines[0].split('/')[-1].split('.')[0]
			values = [ float( n ) for n in lines[ 1 : ] ]
		return pdb, values

	@staticmethod
	def get_prody_interactions(
		pdb_path: str,
		model_index: int = 0,
		interaction_types = ['SBs', 'RIB', 'HBs', 'PiCat', 'HPh', 'DiBs']):

		try:
			ag = load_structure(pdb_path, model_index)
			allinteractions, interactionobj = get_interaction_object(ag)
			matrices = {}
			for interaction_type in interaction_types:
				params = {tp:0 for tp in interaction_types}
				params[interaction_type] = 1
				interaction_matrix = interactionobj.buildInteractionMatrix(**params)
				sparse_matrix = scipy.sparse.csr_matrix(interaction_matrix)
				matrices[interaction_type] = sparse_matrix
			ematrix = interactionobj.buildInteractionMatrixEnergy()#energy_list_type='CS' )
			sparse_ematrix = scipy.sparse.csr_matrix(ematrix)
			matrices['Energy'] = sparse_ematrix
			return matrices
		except Exception as e:
			#print exception and return none
			print( 'prody error:' ,  str( e ))
			return None
	#create features from a monomer pdb file
	def create_features(self, monomerpdb, distance=8, verbose=False, foldxdir=None, add_prody=False,
						debug_step_log_path=None, debug_step_log_flush=False, compute_hbonds=True , **kwargs):
		def step_log(event, step, **fields):
			if debug_step_log_path is None:
				return
			payload = {
				"ts": time.time(),
				"event": event,
				"step": step,
				"pdb_file": monomerpdb if isinstance(monomerpdb, str) else str(monomerpdb),
			}
			payload.update(fields)
			with open(debug_step_log_path, 'a') as dbg:
				dbg.write(json.dumps(payload) + "\n")
				if debug_step_log_flush:
					dbg.flush()

		step_log("start", "create_features")
		if type(monomerpdb) == str:    
			step_log("start", "read_pdb")
			chain = self.read_pdb(monomerpdb)[0]
			step_log("end", "read_pdb")
		else:
			chain = monomerpdb
		chain = [ r for r in chain if PDB.is_aa(r)]

		if len(chain) ==0:
			step_log("end", "create_features", status="empty_chain")
			return None
		step_log("start", "get_angles")
		angles = self.get_angles(chain)
		step_log("end", "get_angles")
		
		assert len(angles) == len(chain), f'angles {len(angles)} != chain {len(chain)}'
		#check if the angles are in the right order
		if angles.iloc[0]['Chain'] != chain[0].get_full_id()[2]:
			raise ValueError('angles and chain do not match')
		if angles.iloc[-1]['Chain'] != chain[-1].get_full_id()[2]:
			raise ValueError('angles and chain do not match')


		step_log("start", "get_coords")
		coords = np.array([r['CA'].get_coord() for r in chain])
		step_log("end", "get_coords")

		bondangles = np.array(angles[['Phi_Angle', 'Psi_Angle' , 'Omega_Angle']])

		if len(angles) ==0:
			return None
		step_log("start", "add_aaproperties")
		angles = self.add_aaproperties(angles , verbose = verbose)
		step_log("end", "add_aaproperties")
		angles = angles.dropna()
		angles = angles.reset_index(drop=True)
		angles = angles.set_index(['Chain', 'Residue_Number'])
		angles = angles.sort_index()
		angles = angles.reset_index()
		angles = angles.drop(['Chain', 'Residue_Number' , 'Residue_Name'], axis=1)
		
		if verbose:
			plt.imshow(angles.iloc[:,-20:])
			plt.show()
		aa = np.array(angles.iloc[:,-20:])
		step_log("start", "get_contact_points")
		contact_points = self.get_contact_points(chain, distance)
		step_log("end", "get_contact_points")
		if verbose:
			print('contacts' , contact_points.shape)
			plt.imshow(contact_points)
			plt.colorbar()
			plt.show()
		
		if compute_hbonds:
			step_log("start", "ret_hbonds")
			hbond_mat, ss = self.ret_hbonds(chain, verbose)
			step_log("end", "ret_hbonds")
			hbond_mat = np.array(hbond_mat)
		else:
			hbond_mat = np.zeros((len(chain), len(chain)))
			ss = np.zeros((len(chain), 3))

		if verbose:
			print('hbond' , hbond_mat.shape)
			plt.imshow(hbond_mat)
			plt.colorbar()
			plt.show()
			plt.spy(ss)
			plt.show()
		#return the angles, amino acid properties, contact points, and hydrogen bonds
		#backbone is just the amino acid chain
		step_log("start", "get_backbone")
		backbone , backbone_rev = self.get_backbone(chain)
		step_log("end", "get_backbone")

		step_log("start", "get_sliding_window")
		window = self.get_sliding_window(len(chain), window = 2)
		window_rev = window.T  # P1-5 fix: was `backbone.T` (the reverse-adjacency, a different feature); mk2 semantics = window transpose
		step_log("end", "get_sliding_window")

		step_log("start", "get_positional_encoding")
		positional_encoding = self.get_positional_encoding( len(chain) , 256)
		step_log("end", "get_positional_encoding")

		if verbose:
			print('positions' , positional_encoding.shape)
			plt.imshow(positional_encoding)
			plt.colorbar()
			plt.show()
		
		angles = pd.concat([angles,pd.DataFrame(positional_encoding)] , axis = 1 )
		
		vals = deepcopy(angles)
		vals = vals.dropna()
		vals = vals.drop( ['single_letter_code'] , axis = 1 )
		vals = vals.values
		vals = vals.astype('float32')

		if verbose:
			print('vals',vals.shape)   
			plt.imshow(vals)
			plt.colorbar()
			plt.show()


		#change the contac matrices to sparse matrices
		contact_points = sparse.csr_matrix(contact_points)
		
		backbone = sparse.csr_matrix(backbone)
		backbone_rev = sparse.csr_matrix(backbone_rev)  # P1-5 fix: was csr(backbone) AFTER backbone was overwritten, so rev==fwd; use the dense reverse matrix from get_backbone

		window = sparse.csr_matrix(window)
		window_rev = sparse.csr_matrix(window_rev)

		hbond_mat = sparse.csr_matrix(hbond_mat)
		step_log("start", "get_plddt")
		plddt = self.get_plddt(chain)/100
		step_log("end", "get_plddt")
		if verbose:
			print('plddt' , plddt.shape)
			plt.plot(plddt)
			plt.ylim([0,1])
			plt.show()

		if foldxdir:
			pdb, values = self.read_foldx_file(foldxdir = foldxdir, pdb = monomerpdb.split('/')[-1].split('.')[0])
			#add the foldx values to the features
			foldx_vals = np.array(values)
			if verbose:
				print('foldx' , foldx_vals.shape)
				print(foldx_vals)
		else:
			foldx_vals = None

		prodymats = None
		if add_prody == True:
			step_log("start", "get_prody_interactions")
			prodymats = self.get_prody_interactions(monomerpdb)
			step_log("end", "get_prody_interactions")
			for key in prodymats:
				if verbose:
					print(f'prody {key}' , prodymats[key].shape)
					plt.imshow(prodymats[key].toarray())
					plt.colorbar()
					plt.show()

		step_log("end", "create_features", status="ok")
		return angles, contact_points, ss , hbond_mat, backbone , backbone_rev , positional_encoding , plddt , aa , bondangles , foldx_vals , coords , window, window_rev , prodymats

	def extract_pdb_coordinates(self, pdb_file, atom_type="CA"):
		"""
		Extract atomic coordinates from a PDB file for a given atom type (default: CA for proteins).

		Args:
			pdb_file: Path to the PDB file.
			atom_type: Atom to extract (e.g., "CA" for alpha-carbons, "C" for carbons).

		Returns:
			coordinates: Tensor of shape (N, 3), where N is the number of residues.
		"""

		aa_dict = {
		'ALA': 'A',
		'ARG': 'R',
		'ASN': 'N',
		'ASP': 'D',
		'CYS': 'C',
		'GLN': 'Q',
		'GLU': 'E',
		'GLY': 'G',
		'HIS': 'H',
		'ILE': 'I',
		'LEU': 'L',
		'LYS': 'K',
		'MET': 'M',
		'PHE': 'F',
		'PRO': 'P',
		'SER': 'S',
		'THR': 'T',
		'TRP': 'W',
		'TYR': 'Y',
		'VAL': 'V'
		}

		if type(pdb_file) == str:    
			chain = self.read_pdb(pdb_file)[0]
		else:
			chain = pdb_file
		
		chain = [ r for r in chain if PDB.is_aa(r)]
		coords = []
		for residue in chain: 
			if residue.get_resname() in aa_dict and atom_type in residue:
				coords.append(residue[atom_type].coord)
		coords = torch.tensor(np.array(coords), dtype=torch.float32)  # (N, 3)
		return coords

	@staticmethod
	def compute_local_frame(coords):
		"""
		Compute rotation matrices and translation vectors between consecutive residues.

		Args:
			coords: (N, 3, 3) Tensor, where each residue has coordinates for N, CA, C atoms

		Returns:
			R_true: (N, 3, 3) Tensor of rotation matrices for each residue's local frame
			t_true: (N-1, 3) Tensor of translation vectors between consecutive residues
		"""
		N = coords.shape[0]
		
		# Define local axes for each residue
		x_axis = coords[:, 2, :] - coords[:, 1, :]  # C - CA
		x_axis = x_axis / torch.norm(x_axis, dim=-1, keepdim=True)  # Normalize

		y_axis = coords[:, 0, :] - coords[:, 1, :]  # N - CA 
		y_axis = y_axis - (torch.sum(y_axis * x_axis, dim=-1, keepdim=True) * x_axis)  # Make orthogonal to x
		y_axis = y_axis / torch.norm(y_axis, dim=-1, keepdim=True)  # Normalize

		z_axis = torch.cross(x_axis, y_axis, dim=-1)  # Ensure right-handed system

		# Construct rotation matrices for each residue's local frame
		R_true = torch.stack([x_axis, y_axis, z_axis], dim=-1)  # (N, 3, 3)

		# Compute translations between consecutive residues (CA_i+1 - CA_i)
		t_true = coords[1:, 1, :] - coords[:-1, 1, :]  # (N-1, 3)

		# Pad translations with zeros to match number of residues
		t_pad = torch.zeros((1, 3), device=coords.device)
		t_true = torch.cat([t_true, t_pad], dim=0)  # (N, 3)

		return R_true, t_true

	
	@staticmethod
	def compute_sidechain_orientation(chain, res_idx1, res_idx2):
		"""
		Calculate the relative side chain orientation between two selected residues.
		Returns the vector from the first residue's CB atom to the second's CB atom,
		the angle between their side chain vectors (CA->CB), their cross product,
		and the distance between the centers of the two side chains.

		Args:
			chain: List of Bio.PDB Residue objects (single chain).
			res_idx1: Index of the first residue in the chain.
			res_idx2: Index of the second residue in the chain.

		Returns:
			dict with keys:
				'cb_vector': np.ndarray, vector from CB1 to CB2 (shape: (3,))
				'sidechain_angle': float, angle (radians) between CA->CB vectors
				'cross_product': np.ndarray, cross product of CA->CB vectors (shape: (3,))
				'sidechain_center_distance': float, distance between side chain centers
		"""
		def get_sidechain_vector(res):
			if 'CA' in res and 'CB' in res:
				return res['CB'].get_coord() - res['CA'].get_coord()
			else:
				return None

		def get_sidechain_center(res):
			# Center of side chain: mean of all atoms except backbone (N, CA, C, O)
			backbone_atoms = {'N', 'CA', 'C', 'O'}
			coords = [atom.get_coord() for atom in res if atom.get_name() not in backbone_atoms]
			if coords:
				return np.mean(coords, axis=0)
			else:
				return None

		res1 = chain[res_idx1]
		res2 = chain[res_idx2]
		if 'CB' not in res1 or 'CB' not in res2 or 'CA' not in res1 or 'CA' not in res2:
			return None

		cb_vector = res2['CB'].get_coord() - res1['CB'].get_coord()
		vec1 = get_sidechain_vector(res1)
		vec2 = get_sidechain_vector(res2)
		if vec1 is None or vec2 is None:
			return None

		# Normalize vectors
		vec1_norm = vec1 / (np.linalg.norm(vec1) + EPS)
		vec2_norm = vec2 / (np.linalg.norm(vec2) + EPS)
		# Compute angle between vectors
		cos_angle = np.clip(np.dot(vec1_norm, vec2_norm), -1.0, 1.0)
		angle = np.arccos(cos_angle)
		# Compute cross product
		cross_product = np.cross(vec1_norm, vec2_norm)

		# Compute side chain centers and their distance
		center1 = get_sidechain_center(res1)
		center2 = get_sidechain_center(res2)
		if center1 is not None and center2 is not None:
			sidechain_center_distance = np.linalg.norm(center2 - center1)
		else:
			sidechain_center_distance = None

		return {
			'cb_vector': cb_vector,
			'sidechain_angle': angle,
			'cross_product': cross_product,
			'sidechain_center_distance': sidechain_center_distance
		}


	@staticmethod
	def sparse2pairs(sparsemat):
		sparsemat = scipy.sparse.find(sparsemat)
		return np.vstack([sparsemat[0],sparsemat[1]])

	def complex2pyg(self , pdbchain1, pdbchain2  , identifier=None,  verbose = False):
		#should be called with two biopython chains
		data = HeteroData()
		contact_points = self.get_contact_points_complex(pdbchain1, pdbchain2, distance = 15 )
		contact_points = sparse.csr_matrix(contact_points)
		contacts = self.sparse2pairs(contact_points)
		data['res','contactPointsComplex', 'res'].edge_index = torch.tensor(contacts, dtype=torch.long)
		return data
		
	def struct2pyg(self , pdbchain  , foldxdir= None , identifier=None,  verbose = False , include_chain = False , add_prody = False , **kwargs):
		data = HeteroData()
		debug_step_log_path = kwargs.pop('debug_step_log_path', None)
		debug_step_log_flush = kwargs.pop('debug_step_log_flush', False)

		def step_log(event, step, **fields):
			if debug_step_log_path is None:
				return
			payload = {
				"ts": time.time(),
				"event": event,
				"step": step,
				"pdb_file": pdbchain if isinstance(pdbchain, str) else str(pdbchain),
			}
			payload.update(fields)
			with open(debug_step_log_path, 'a') as dbg:
				dbg.write(json.dumps(payload) + "\n")
				if debug_step_log_flush:
					dbg.flush()

		step_log("start", "struct2pyg")
		#transform a structure chain into a pytorch geometric graph
		#get the adjacency matrices
		#try:
		step_log("start", "create_features")
		xdata = self.create_features(
			pdbchain,
			verbose=verbose,
			foldxdir=foldxdir,
			add_prody=add_prody,
			debug_step_log_path=debug_step_log_path,
			debug_step_log_flush=debug_step_log_flush,
			**kwargs,
		)
		step_log("end", "create_features")
		try:
			step_log("start", "pdb_chain_fft")
			fft1r, fft1i, fft2r , fft2i  = self.pdb_chain_fft(pdbchain , cutoff_1d = 80, cutoff_2d = 25)
			#transform the ffts into tensors
			fft1r = torch.tensor(fft1r, dtype=torch.float32)
			fft1i = torch.tensor(fft1i, dtype=torch.float32)
			fft2r = torch.tensor(fft2r, dtype=torch.float32)
			fft2i = torch.tensor(fft2i, dtype=torch.float32)
			step_log("end", "pdb_chain_fft")

		except:
			step_log("end", "struct2pyg", status="fft_failed")
			return None

		#except:
		#	return None
		if xdata is not None:
			angles, contact_points, ss , hbond_mat , backbone , backbone_rev , positional_encoding , plddt ,aa , bondangles , foldx_vals , coords , window , window_rev , prodymats = xdata
		else:
			step_log("end", "struct2pyg", status="no_features")
			return None
		if len(angles) ==0:
			step_log("end", "struct2pyg", status="empty_angles")
			return None
		if type(pdbchain) == str:
			identifier = pdbchain.split('/')[-1].split('.')[0]
			if include_chain:
				chain = self.read_pdb(pdbchain)[0]
				identifier = identifier + chain.get_id()
		#if the chain is a bio.pdb chain object
		elif type(pdbchain) == PDB.Chain.Chain:
			identifier = pdbchain.get_id()
		else:
			raise 'chain must be a string of a file or a Bio.PDB.Chain.Chain object'
		
		data.identifier = identifier
		angles = angles.drop(['single_letter_code'], axis=1)
		angles.fillna(0, inplace=True)
		#just keep the amino acid 1 hot encoding
		#add the amino acid 1 hot to dataset. use for training
		data['AA'].x = torch.tensor(aa, dtype=torch.float32)
		if foldx_vals is not None:
			#add the foldx values to the dataset
			data['Foldx'].x = torch.tensor(foldx_vals, dtype=torch.float32)
		data['coords'].x = torch.tensor(coords, dtype=torch.float32)
		# Extract N, CA, C atom coordinates per residue (N, 3, 3)
		step_log("start", "extract_pdb_coordinates")
		residue_frames = torch.stack([
			self.extract_pdb_coordinates(pdbchain, atom_type="N"),
			self.extract_pdb_coordinates(pdbchain, atom_type="CA"),
			self.extract_pdb_coordinates(pdbchain, atom_type="C"),
		], dim=1)
		step_log("end", "extract_pdb_coordinates")
		# Compute ground truth transformations
		data['R_true'].x , data['t_true'].x= self.compute_local_frame(residue_frames)
		data['bondangles'].x = torch.tensor(bondangles, dtype=torch.float32)
		data['plddt'].x = torch.tensor(plddt, dtype=torch.float32)
		data['positions'].x = torch.tensor( positional_encoding, dtype=torch.float32)
		#use the amino acid properties as the node features
		angles = torch.tensor(angles.values, dtype=torch.float32)
		#data['res'].x = angles
		#add the angles and props df w the frames to residues 
		data['res'].x = torch.cat( [angles, data['R_true'].x.view(-1,9) , data['t_true'].x], dim = 1)
		
		data[ 'fourier1dr'].x = torch.tensor(fft1r, dtype=torch.float32)
		data[ 'fourier1di'].x = torch.tensor(fft1i, dtype=torch.float32)
		
		data[ 'fourier2dr'].x = torch.tensor(fft2r, dtype=torch.float32)
		data[ 'fourier2di'].x = torch.tensor(fft2i, dtype=torch.float32)
		data['ss'].x = torch.tensor(ss, dtype=torch.float32)

		#add god node with feature 1
		data['godnode'].x = torch.tensor(np.ones((1,5)), dtype=torch.float32)
		data['godnode4decoder'].x = torch.tensor(np.ones((1,5)), dtype=torch.float32)
		#get the edge features
		data['res','backbone','res'].edge_attr = torch.tensor(backbone.data, dtype=torch.float32)
		data['res','backbonerev','res'].edge_attr = torch.tensor(backbone_rev.data, dtype=torch.float32)
		data['res','contactPoints', 'res'].edge_attr = torch.tensor(contact_points.data, dtype=torch.float32)
		data['res','hbond', 'res'].edge_attr = torch.tensor(hbond_mat.data, dtype=torch.float)
		data['res','window', 'res'].edge_attr = torch.tensor(window.data, dtype=torch.float32)
		data['res','windowrev', 'res'].edge_attr = torch.tensor(window_rev.data, dtype=torch.float32)
		
		if prodymats is not None:
			for key in prodymats:
				edge_index = self.sparse2pairs(prodymats[key])
				data['res', f'prody_{key}', 'res'].edge_index = torch.tensor(edge_index, dtype=torch.long)
				data['res', f'prody_{key}', 'res'].edge_attr = torch.tensor(prodymats[key].data, dtype=torch.float32)
			

		#fully_connected = sparse.csr_matrix(np.ones((len(angles), len(angles))))
		
		
		backbone = self.sparse2pairs(backbone)
		backbone_rev = self.sparse2pairs(backbone_rev)
		contact_points = self.sparse2pairs(contact_points)
		hbond_mat = self.sparse2pairs(hbond_mat)
		window = self.sparse2pairs(window)
		window_rev = self.sparse2pairs(window_rev)
		

		#get the adjacency matrices into tensors
		data['res','backbone','res'].edge_index = torch.tensor(backbone,  dtype=torch.long )
		data['res','backbonerev','res'].edge_index = torch.tensor(backbone_rev,  dtype=torch.long )
		data['res','contactPoints', 'res'].edge_index = torch.tensor(contact_points,  dtype=torch.long )    
		data['res','hbond', 'res'].edge_index = torch.tensor(hbond_mat,  dtype=torch.long )
		data['res','window', 'res'].edge_index = torch.tensor(window,  dtype=torch.long )
		data['res','windowrev', 'res'].edge_index = torch.tensor(window_rev,  dtype=torch.long )
		
		# Create edges from godnode to residues
		sparse_godnode = np.vstack([[ i for i in range(len(angles))], np.zeros(len(angles))])
		#copy and flip rows
		sparse_godnode2res = np.vstack([np.zeros(len(angles)), [ i for i in range(len(angles)) ] ])
		
		# Assign edges
		data['res', 'informs', 'godnode'].edge_index = torch.tensor(sparse_godnode, dtype=torch.long)
		data['godnode', 'informs', 'res'].edge_index = torch.tensor(sparse_godnode2res, dtype=torch.long)

		# Repeat for godnode4decoder
		data['res', 'informs', 'godnode4decoder'].edge_index = torch.tensor(sparse_godnode, dtype=torch.long)
		data['godnode4decoder', 'informs', 'res'].edge_index = torch.tensor(sparse_godnode2res, dtype=torch.long)
		
		#to undirected
		#add self loops
		data['res','contactPoints', 'res'].edge_index ,  data['res','contactPoints', 'res'].edge_attr =torch_geometric.utils.to_undirected(  data['res','contactPoints', 'res'].edge_index , data['res','contactPoints', 'res'].edge_attr )
		data['res','hbond', 'res'].edge_index ,  data['res','hbond', 'res'].edge_attr =torch_geometric.utils.to_undirected(  data['res','hbond', 'res'].edge_index , data['res','hbond', 'res'].edge_attr )
		data['res','backbone','res'].edge_index = torch_geometric.utils.add_self_loops(data['res','backbone','res'].edge_index)[0]
		data['res','backbonerev','res'].edge_index  = torch_geometric.utils.add_self_loops(data['res','backbonerev','res'].edge_index)[0]
		
		#data['res' , 'window' , 'res'].edge_index = torch_geometric.utils.to_undirected(data['res' , 'backbone' , 'res'].edge_index)
		#data['res' , 'windowrev' , 'res'].edge_index = torch_geometric.utils.to_undirected(data['res' , 'backbonerev' , 'res'].edge_index)
		
		#replace all nan values with 0
		data['res'].x[torch.isnan(data['res'].x)] = 0
		data['bondangles'].x[torch.isnan(data['bondangles'].x)] = 0
		data['plddt'].x[torch.isnan(data['plddt'].x)] = 0
		data['positions'].x[torch.isnan(data['positions'].x)] = 0
		data['coords'].x[torch.isnan(data['coords'].x)] = 0
		try:
			data['Foldx'].x[torch.isnan(data['Foldx'].x)] = 0
		except:
			#remove foldx
			del data['Foldx']

		step_log("end", "struct2pyg", status="ok")
		return data

	def process_single_pdb(self, pdb, **keywargs):
		"""Process a single PDB file."""
		try:
			# Create a new instance of PDB2PyG for this process
			hetero_data = self.struct2pyg(pdb, **keywargs)
			return (hetero_data, pdb, None)
		except Exception:
			return (None, pdb, traceback.format_exc())
	
	#create a function to store the pytorch geometric data in a hdf5 file
	def store_pyg_mp(self, pdbfiles, filename, ncpu=4, verbose=False, timeout=100, retry_on_timeout=False, debug_log_path=None, debug_log_flush=False, start_method=None, chunk_size=None, **kwargs):
		"""Store pytorch geometric data in HDF5 file using multiprocessing."""
		# Prepare arguments for multiprocessing
		args_list = [pdb_file for pdb_file in pdbfiles]
		checkpoint_manifest = kwargs.pop('checkpoint_manifest', None)
		output_mode = kwargs.pop('output_mode', 'w')
		completed_paths = set()
		if checkpoint_manifest and os.path.exists(checkpoint_manifest):
			with open(checkpoint_manifest, 'r', encoding='utf-8') as handle:
				payload = json.load(handle)
			completed_paths = {os.path.abspath(path) for path in payload.get('completed', [])}
		debug_log = open(debug_log_path, 'a') if debug_log_path else None

		def log_event(event, pdb_file, **fields):
			if debug_log is None:
				return
			payload = {
				"ts": time.time(),
				"event": event,
				"pdb_file": pdb_file,
			}
			payload.update(fields)
			debug_log.write(json.dumps(payload) + "\n")
			if debug_log_flush:
				debug_log.flush()
		
		# Process files in parallel and write to HDF5 as they complete
		with h5py.File(filename, mode=output_mode) as f:
			structs_group = f.require_group('structs')
			ctx = mp.get_context(start_method) if start_method else None
			with pebble.ProcessPool(max_workers=ncpu, context=ctx) as pool:
				failed_files = []
				successful_count = 0
				pbar = tqdm.tqdm(total=len(pdbfiles), desc="Processing and storing PDB files")
				chunk_size = chunk_size or len(args_list)
				for chunk_start in range(0, len(args_list), chunk_size):
					chunk = args_list[chunk_start:chunk_start + chunk_size]
					# Submit chunk tasks and get futures
					futures = []
					for arg in chunk:
						future = pool.schedule(self.process_single_pdb, args=(arg,), kwargs=kwargs, timeout=timeout)
						futures.append(future)
					future_to_pdb = {future: pdb_file for future, pdb_file in zip(futures, chunk)}
					future_start = {future: time.time() for future in futures}
					for pdb_file in chunk:
						log_event("scheduled", pdb_file, timeout=timeout)
					# Process results as they complete
					for future in futures:
						try:
							result = future.result()
						except Exception as e:
							if verbose:
								print(f"Error processing future: {str(e)}")
								print(traceback.format_exc())

							# Handle timeout or other exceptions
							pdb_file = future_to_pdb.get(future, "<unknown>")
							elapsed = time.time() - future_start.get(future, time.time())
							log_event("future_error", pdb_file, elapsed=elapsed, error=str(e))
							if retry_on_timeout:
								retry_data, retry_pdb, retry_error = self.process_single_pdb(pdb_file, **kwargs)
								if retry_error:
									log_event("retry_error", retry_pdb, error=retry_error)
									failed_files.append((retry_pdb, f"Retry exception: {retry_error}"))
									pbar.update(1)
									continue
								if not retry_data:
									log_event("retry_no_data", retry_pdb)
									failed_files.append((retry_pdb, "Retry returned no data"))
									pbar.update(1)
									continue
								# Write retry result directly to HDF5
								try:
									if not hasattr(retry_data, 'identifier'):
										log_event("retry_missing_identifier", retry_pdb)
										failed_files.append((retry_pdb, "No identifier in hetero_data (retry)"))
										pbar.update(1)
										continue

									identifier = retry_data.identifier
									struct_group = structs_group.create_group(identifier)
									node_group = struct_group.create_group('node')
									for node_type in retry_data.node_types:
										if retry_data[node_type].x is not None:
											type_group = node_group.create_group(node_type)
											type_group.create_dataset('x', data=retry_data[node_type].x.numpy())
									edge_group = struct_group.create_group('edge')
									for edge_type in retry_data.edge_types:
										edge_name = f'{edge_type[0]}_{edge_type[1]}_{edge_type[2]}'
										type_group = edge_group.create_group(edge_name)
										if retry_data[edge_type].edge_index is not None:
											type_group.create_dataset(
												'edge_index',
												data=retry_data[edge_type].edge_index.numpy()
											)
										if (hasattr(retry_data[edge_type], 'edge_attr') and
											retry_data[edge_type].edge_attr is not None):
											type_group.create_dataset(
												'edge_attr',
												data=retry_data[edge_type].edge_attr.numpy()
											)
									successful_count += 1
									log_event("retry_success", retry_pdb)
									pbar.update(1)
									continue
								except Exception as retry_store_error:
									if verbose:
										print(f"Error storing retry data for {identifier}: {str(retry_store_error)}")
									log_event("retry_store_error", retry_pdb, error=str(retry_store_error))
									failed_files.append((retry_pdb, f"Retry storage error: {str(retry_store_error)}"))
									pbar.update(1)
									continue

							failed_files.append((pdb_file, f"Future exception: {str(e)}"))
							pbar.update(1)
							continue
					hetero_data, pdb_file, error = result
					
					if error:
						if verbose:
							print(f"Error processing {pdb_file}: {error}")
						log_event("process_error", pdb_file, error=error)
						failed_files.append((pdb_file, error))
						pbar.update(1)
						continue
					
					if not hetero_data:
						if verbose:
							print(f"No data returned for {pdb_file}")
						log_event("no_data", pdb_file)
						failed_files.append((pdb_file, "No data returned"))
						pbar.update(1)
						continue
					
					# Write directly to HDF5
					try:
						if not hasattr(hetero_data, 'identifier'):
							log_event("missing_identifier", pdb_file)
							failed_files.append((pdb_file, "No identifier in hetero_data"))
							pbar.update(1)
							continue
							
						identifier = hetero_data.identifier
						struct_group = structs_group.create_group(identifier)
						
						# Store node features
						node_group = struct_group.create_group('node')
						for node_type in hetero_data.node_types:
							if hetero_data[node_type].x is not None:
								type_group = node_group.create_group(node_type)
								type_group.create_dataset('x', data=hetero_data[node_type].x.numpy())
						
						# Store edge features
						edge_group = struct_group.create_group('edge')
						for edge_type in hetero_data.edge_types:
							edge_name = f'{edge_type[0]}_{edge_type[1]}_{edge_type[2]}'
							type_group = edge_group.create_group(edge_name)
							
							if hetero_data[edge_type].edge_index is not None:
								type_group.create_dataset(
									'edge_index',
									data=hetero_data[edge_type].edge_index.numpy()
								)
							
							if (hasattr(hetero_data[edge_type], 'edge_attr') and 
								hetero_data[edge_type].edge_attr is not None):
								type_group.create_dataset(
									'edge_attr',
									data=hetero_data[edge_type].edge_attr.numpy()
								)
						
						successful_count += 1
						completed_paths.add(os.path.abspath(pdb_file))
						if checkpoint_manifest:
							self._update_checkpoint_manifest(checkpoint_manifest, completed_paths)
						elapsed = time.time() - future_start.get(future, time.time())
						log_event("success", pdb_file, elapsed=elapsed)
					
					except Exception as e:
						if verbose:
							print(f"Error storing data for {identifier}: {str(e)}")
						log_event("store_error", pdb_file, error=str(e))
						failed_files.append((pdb_file, f"Storage error: {str(e)}"))
						pbar.update(1)
						continue
					pbar.update(1)

				pbar.close()

		if debug_log is not None:
			debug_log.close()
		
		if verbose:
			print(f"\nSuccessfully processed and stored: {successful_count}/{len(pdbfiles)}")
			if failed_files:
				print(f"Failed files ({len(failed_files)}):")
				for pdb_file, error in failed_files:
					print(f"  {pdb_file}: {error}")
			
		return failed_files

	def store_pyg_mp_pool(self, pdbfiles, filename, ncpu=4, verbose=False, chunksize=1,
								  start_method=None, maxtasksperchild=None,
								  debug_log_path=None, debug_log_flush=False, **kwargs):
		"""Store pytorch geometric data in HDF5 using multiprocessing.Pool."""
		args_list = [pdb_file for pdb_file in pdbfiles]
		checkpoint_manifest = kwargs.pop('checkpoint_manifest', None)
		completed_paths = set()
		if checkpoint_manifest and os.path.exists(checkpoint_manifest):
			with open(checkpoint_manifest, 'r', encoding='utf-8') as handle:
				payload = json.load(handle)
			completed_paths = {os.path.abspath(path) for path in payload.get('completed', [])}
		debug_log = open(debug_log_path, 'a') if debug_log_path else None

		def log_event(event, pdb_file, **fields):
			if debug_log is None:
				return
			payload = {
				"ts": time.time(),
				"event": event,
				"pdb_file": pdb_file,
			}
			payload.update(fields)
			debug_log.write(json.dumps(payload) + "\n")
			if debug_log_flush:
				debug_log.flush()

		failed_files = []
		successful_count = 0

		with h5py.File(filename, mode=output_mode) as f:
			structs_group = f.require_group('structs')
			ctx = mp.get_context(start_method) if start_method else mp.get_context()
			pool = ctx.Pool(
				processes=ncpu,
				initializer=_init_pdb2pyg_worker,
				initargs=(self.aapropcsv, kwargs),
				maxtasksperchild=maxtasksperchild,
			)
			try:
				for pdb_file in args_list:
					log_event("scheduled", pdb_file, chunksize=chunksize)

				results_iter = pool.imap_unordered(_process_pdb_worker, args_list, chunksize=chunksize)
				for hetero_data, pdb_file, error in tqdm.tqdm(
					results_iter,
					total=len(args_list),
					desc="Processing and storing PDB files (Pool)",
				):
					if error:
						if verbose:
							print(f"Error processing {pdb_file}: {error}")
						log_event("process_error", pdb_file, error=error)
						failed_files.append((pdb_file, error))
						continue

					if not hetero_data:
						if verbose:
							print(f"No data returned for {pdb_file}")
						log_event("no_data", pdb_file)
						failed_files.append((pdb_file, "No data returned"))
						continue

					try:
						if not hasattr(hetero_data, 'identifier'):
							log_event("missing_identifier", pdb_file)
							failed_files.append((pdb_file, "No identifier in hetero_data"))
							continue

						identifier = hetero_data.identifier
						struct_group = structs_group.create_group(identifier)

						# Store node features
						node_group = struct_group.create_group('node')
						for node_type in hetero_data.node_types:
							if hetero_data[node_type].x is not None:
								type_group = node_group.create_group(node_type)
								type_group.create_dataset('x', data=hetero_data[node_type].x.numpy())

						# Store edge features
						edge_group = struct_group.create_group('edge')
						for edge_type in hetero_data.edge_types:
							edge_name = f'{edge_type[0]}_{edge_type[1]}_{edge_type[2]}'
							type_group = edge_group.create_group(edge_name)

							if hetero_data[edge_type].edge_index is not None:
								type_group.create_dataset(
									'edge_index',
									data=hetero_data[edge_type].edge_index.numpy()
								)

							if (hasattr(hetero_data[edge_type], 'edge_attr') and
								hetero_data[edge_type].edge_attr is not None):
								type_group.create_dataset(
									'edge_attr',
									data=hetero_data[edge_type].edge_attr.numpy()
								)

						successful_count += 1
						completed_paths.add(os.path.abspath(pdb_file))
						if checkpoint_manifest:
							self._update_checkpoint_manifest(checkpoint_manifest, completed_paths)
						log_event("success", pdb_file)
					except Exception as e:
						if verbose:
							print(f"Error storing data for {pdb_file}: {str(e)}")
						log_event("store_error", pdb_file, error=str(e))
						failed_files.append((pdb_file, f"Storage error: {str(e)}"))
			finally:
				pool.close()
				pool.join()

		if debug_log is not None:
			debug_log.close()

		if verbose:
			print(f"\nSuccessfully processed and stored: {successful_count}/{len(args_list)}")
			if failed_files:
				print(f"Failed files ({len(failed_files)}):")
				for pdb_file, error in failed_files:
					print(f"  {pdb_file}: {error}")

		return failed_files

	def store_pyg_mp_polling(self, pdbfiles, filename, ncpu=4, verbose=False,
									timeout=None, poll_interval=0.5,
									retry_on_timeout=False,
									start_method=None,
									debug_log_path=None, debug_log_flush=False, **kwargs):
		"""Store pytorch geometric data in HDF5 using manual Process start/join with polling."""
		args_list = list(pdbfiles)
		debug_log = open(debug_log_path, 'a') if debug_log_path else None

		def log_event(event, pdb_file, **fields):
			if debug_log is None:
				return
			payload = {
				"ts": time.time(),
				"event": event,
				"pdb_file": pdb_file,
			}
			payload.update(fields)
			debug_log.write(json.dumps(payload) + "\n")
			if debug_log_flush:
				debug_log.flush()

		failed_files = []
		successful_count = 0
		ctx = mp.get_context(start_method) if start_method else mp.get_context()
		result_queue = ctx.Queue()
		pending = list(args_list)
		active = {}
		completed = set()

		def launch_one(pdb_file):
			proc = ctx.Process(
				target=_process_pdb_worker_queue,
				args=(pdb_file, self.aapropcsv, kwargs, result_queue),
			)
			proc.daemon = False
			proc.start()
			active[pdb_file] = {
				"proc": proc,
				"start": time.time(),
			}
			log_event("scheduled", pdb_file)

		# Prime the worker pool
		for _ in range(min(ncpu, len(pending))):
			launch_one(pending.pop(0))

		with h5py.File(filename, mode='w') as f:
			structs_group = f.create_group('structs')
			pbar = tqdm.tqdm(total=len(args_list), desc="Processing and storing PDB files (Polling)")

			while active or pending:
				# Poll for results
				try:
					pdb_file, hetero_data, error = result_queue.get(timeout=poll_interval)
					completed.add(pdb_file)
					proc_info = active.pop(pdb_file, None)
					if proc_info is not None:
						proc_info["proc"].join(timeout=0.1)

					if error:
						if verbose:
							print(f"Error processing {pdb_file}: {error}")
						log_event("process_error", pdb_file, error=error)
						failed_files.append((pdb_file, error))
					else:
						if not hetero_data:
							if verbose:
								print(f"No data returned for {pdb_file}")
							log_event("no_data", pdb_file)
							failed_files.append((pdb_file, "No data returned"))
						else:
							try:
								if not hasattr(hetero_data, 'identifier'):
									log_event("missing_identifier", pdb_file)
									failed_files.append((pdb_file, "No identifier in hetero_data"))
								else:
									identifier = hetero_data.identifier
									struct_group = structs_group.create_group(identifier)

									# Store node features
									node_group = struct_group.create_group('node')
									for node_type in hetero_data.node_types:
										if hetero_data[node_type].x is not None:
											type_group = node_group.create_group(node_type)
											type_group.create_dataset('x', data=hetero_data[node_type].x.numpy())

									# Store edge features
									edge_group = struct_group.create_group('edge')
									for edge_type in hetero_data.edge_types:
										edge_name = f'{edge_type[0]}_{edge_type[1]}_{edge_type[2]}'
										type_group = edge_group.create_group(edge_name)

										if hetero_data[edge_type].edge_index is not None:
											type_group.create_dataset(
												'edge_index',
												data=hetero_data[edge_type].edge_index.numpy()
											)

										if (hasattr(hetero_data[edge_type], 'edge_attr') and
											hetero_data[edge_type].edge_attr is not None):
											type_group.create_dataset(
												'edge_attr',
												data=hetero_data[edge_type].edge_attr.numpy()
											)

								successful_count += 1
								log_event("success", pdb_file)
							except Exception as e:
								if verbose:
									print(f"Error storing data for {pdb_file}: {str(e)}")
								log_event("store_error", pdb_file, error=str(e))
								failed_files.append((pdb_file, f"Storage error: {str(e)}"))
					pbar.update(1)
				except Exception:
					# No result yet; continue to timeout checks
					pass

				# Timeout checks
				if timeout is not None:
					now = time.time()
					for pdb_file in list(active.keys()):
						proc_info = active[pdb_file]
						elapsed = now - proc_info["start"]
						if elapsed > timeout:
							proc = proc_info["proc"]
							if proc.is_alive():
								proc.terminate()
								proc.join(timeout=1)
							log_event("timeout", pdb_file, elapsed=elapsed)
							active.pop(pdb_file, None)
							if retry_on_timeout:
								retry_data, retry_pdb, retry_error = self.process_single_pdb(pdb_file, **kwargs)
								if retry_error:
									log_event("retry_error", retry_pdb, error=retry_error)
									failed_files.append((retry_pdb, f"Retry exception: {retry_error}"))
								elif not retry_data:
									log_event("retry_no_data", retry_pdb)
									failed_files.append((retry_pdb, "Retry returned no data"))
								else:
									try:
										if not hasattr(retry_data, 'identifier'):
											log_event("retry_missing_identifier", retry_pdb)
											failed_files.append((retry_pdb, "No identifier in hetero_data (retry)"))
										else:
											identifier = retry_data.identifier
											struct_group = structs_group.create_group(identifier)
											node_group = struct_group.create_group('node')
											for node_type in retry_data.node_types:
												if retry_data[node_type].x is not None:
													type_group = node_group.create_group(node_type)
													type_group.create_dataset('x', data=retry_data[node_type].x.numpy())

											edge_group = struct_group.create_group('edge')
											for edge_type in retry_data.edge_types:
												edge_name = f'{edge_type[0]}_{edge_type[1]}_{edge_type[2]}'
												type_group = edge_group.create_group(edge_name)
												if retry_data[edge_type].edge_index is not None:
													type_group.create_dataset(
														'edge_index',
														data=retry_data[edge_type].edge_index.numpy()
													)
												if (hasattr(retry_data[edge_type], 'edge_attr') and
													retry_data[edge_type].edge_attr is not None):
													type_group.create_dataset(
														'edge_attr',
														data=retry_data[edge_type].edge_attr.numpy()
													)
											successful_count += 1
											log_event("retry_success", retry_pdb)
									except Exception as retry_store_error:
										if verbose:
											print(f"Error storing retry data for {retry_pdb}: {str(retry_store_error)}")
										log_event("retry_store_error", retry_pdb, error=str(retry_store_error))
										failed_files.append((retry_pdb, f"Retry storage error: {str(retry_store_error)}"))
							else:
								failed_files.append((pdb_file, f"Timeout after {elapsed:.2f}s"))
							pbar.update(1)

				# Launch new tasks to keep workers busy
				while pending and len(active) < ncpu:
					launch_one(pending.pop(0))

				# Detect crashed processes with no result
				for pdb_file in list(active.keys()):
					proc = active[pdb_file]["proc"]
					if not proc.is_alive() and pdb_file not in completed:
						proc.join(timeout=0.1)
						log_event("process_exited", pdb_file)
						active.pop(pdb_file, None)
						failed_files.append((pdb_file, "Process exited without result"))
						pbar.update(1)

			pbar.close()

		if debug_log is not None:
			debug_log.close()

		if verbose:
			print(f"\nSuccessfully processed and stored: {successful_count}/{len(args_list)}")
			if failed_files:
				print(f"Failed files ({len(failed_files)}):")
				for pdb_file, error in failed_files:
					print(f"  {pdb_file}: {error}")

		return failed_files

	
	def _update_checkpoint_manifest(self, checkpoint_manifest, completed_paths):
		if not checkpoint_manifest:
			return
		completed_paths = {os.path.abspath(path) for path in completed_paths}
		payload = {'completed': sorted(str(path) for path in completed_paths)}
		with open(checkpoint_manifest, 'w', encoding='utf-8') as handle:
			json.dump(payload, handle, indent=2)

	#create a function to store the pytorch geometric data in a hdf5 file
	def store_pyg(self, pdbfiles, filename, foldxdir = None, include_chain = False, add_prody = False, verbose = True , **kwargs):
		checkpoint_manifest = kwargs.pop('checkpoint_manifest', None)
		output_mode = kwargs.pop('output_mode', 'w')
		completed_paths = set()
		if checkpoint_manifest and os.path.exists(checkpoint_manifest):
			with open(checkpoint_manifest, 'r', encoding='utf-8') as handle:
				payload = json.load(handle)
			completed_paths = {os.path.abspath(path) for path in payload.get('completed', [])}
		with h5py.File(filename , mode = output_mode) as f:
			for pdbfile in  tqdm.tqdm( pdbfiles ):                    
				if verbose:
					print(pdbfile)
				hetero_data = None
				try:
					hetero_data = self.struct2pyg(pdbfile , foldxdir = foldxdir , include_chain = include_chain , verbose = verbose , add_prody = add_prody , **kwargs)
					if hetero_data:
						identifier = hetero_data.identifier
						if identifier in f:
							completed_paths.add(os.path.abspath(pdbfile))
							if checkpoint_manifest:
								self._update_checkpoint_manifest(checkpoint_manifest, completed_paths)
							continue
						f.create_group(identifier)
						for node_type in hetero_data.node_types:
							if hetero_data[node_type].x is not None:
								node_group = f.create_group(f'structs/{identifier}/node/{node_type}')
								node_group.create_dataset('x', data=hetero_data[node_type].x.numpy())
						# Iterate over edge types and their connections
						for edge_type in hetero_data.edge_types:
							# edge_type is a tuple: (src_node_type, relation_type, dst_node_type)
							edge_group = f.create_group(f'structs/{identifier}/edge/{edge_type[0]}_{edge_type[1]}_{edge_type[2]}')
							if hetero_data[edge_type].edge_index is not None:
								edge_group.create_dataset('edge_index', data=hetero_data[edge_type].edge_index.numpy())
							# If there are edge features, save them too
							if hasattr(hetero_data[edge_type], 'edge_attr') and hetero_data[edge_type].edge_attr is not None:
								edge_group.create_dataset('edge_attr', data=hetero_data[edge_type].edge_attr.numpy())
							#todo. store some other data. sequence. uniprot info etc.
						completed_paths.add(os.path.abspath(pdbfile))
						if checkpoint_manifest:
							self._update_checkpoint_manifest(checkpoint_manifest, completed_paths)
				except:
					#pring traceback
					print(traceback.format_exc())
					print('err' , pdbfile )
			#close the file
			f.close()

	
	def store_pyg_complexdata(self, pdbfiles, filename, verbose=False):
		"""
		Store protein complex data from multiple PDB files into an HDF5 file.
		
		Args:
			pdbfiles: List of PDB filenames to process
			filename: Output HDF5 filename
			verbose: Whether to print detailed information during processing
		"""
		with h5py.File(filename, mode='w') as f:
			# Create root group for structures
			structs_group = f.create_group('structs')
			
			for pdbfile in tqdm.tqdm(pdbfiles):
				try:
					# Load the PDB and get chains
					chains = self.read_pdb(pdbfile)
					
					if verbose:
						print(f"Processing {pdbfile}")
						print(f"Found {len(chains)} chains with lengths: {[len(list(c.get_residues())) for c in chains]}")
					
					# Skip if file doesn't have multiple chains
					if not chains or len(chains) < 2:
						print(f"Warning: {pdbfile} doesn't have multiple chains - skipping")
						continue
					
					# Extract identifier (PDB code)
					identifier = pdbfile.split('/')[-1].split('.')[0]
					
					# Create structure group
					struct_group = structs_group.create_group(identifier)
					
					# Add structure metadata
					struct_group.attrs['num_chains'] = len(chains)
					struct_group.attrs['filename'] = os.path.basename(pdbfile)
					
					# Create chains group
					chains_group = struct_group.create_group('chains')
					
					# Process individual chains
					valid_chain_ids = []
					for i, chain in enumerate(chains):
						chain_id = str(i)
						try:
							hetero_data = self.struct2pyg(chain)
							if hetero_data:
								# Store chain data
								chain_group = chains_group.create_group(chain_id)
								
								# Store chain metadata
								if hasattr(chain, 'id'):
									chain_group.attrs['chain_id'] = chain.id
									
								# Get chain sequence
								sequence = ''.join([self.revmap_aa.get(int(aa), 'X') for aa in torch.argmax(hetero_data['AA'].x, dim=1).numpy()])
								chain_group.attrs['sequence'] = sequence
								chain_group.attrs['length'] = len(sequence)
								
								# Store node features
								node_group = chain_group.create_group('node')
								for node_type in hetero_data.node_types:
									if hetero_data[node_type].x is not None:
										type_group = node_group.create_group(node_type)
										type_group.create_dataset('x', data=hetero_data[node_type].x.numpy())
								
								# Store edge features
								edge_group = chain_group.create_group('edge')
								for edge_type in hetero_data.edge_types:
									# Format edge type for storage
									edge_name = f"{edge_type[0]}_{edge_type[1]}_{edge_type[2]}"
									type_group = edge_group.create_group(edge_name)
									
									if hetero_data[edge_type].edge_index is not None:
										type_group.create_dataset('edge_index', data=hetero_data[edge_type].edge_index.numpy())
									
									if hasattr(hetero_data[edge_type], 'edge_attr') and hetero_data[edge_type].edge_attr is not None:
										type_group.create_dataset('edge_attr', data=hetero_data[edge_type].edge_attr.numpy())
								
								valid_chain_ids.append(chain_id)
						except Exception as e:
							if verbose:
								print(f"Error processing chain {i} in {pdbfile}: {str(e)}")
								traceback.print_exc()
					
					# Only process interfaces if we have at least 2 valid chains
					if len(valid_chain_ids) >= 2:
						# Create complex group for interfaces
						complex_group = struct_group.create_group('complex')
						
						# Process chain pairs for interfaces
						for i in range(len(valid_chain_ids)):
							for j in range(i+1, len(valid_chain_ids)):
								c1_idx = int(valid_chain_ids[i])
								c2_idx = int(valid_chain_ids[j])
								c1 = chains[c1_idx]
								c2 = chains[c2_idx]
								
								try:
									# Generate interface graph
									hetero_data = self.complex2pyg(c1, c2)
									
									# Only store if there are actual contacts
									if (hetero_data and 
										('res', 'contactPointsComplex', 'res') in hetero_data.edge_types and 
										hetero_data['res', 'contactPointsComplex', 'res'].edge_index.shape[1] > 0):
										
										# Create interface group
										pair_id = f"{valid_chain_ids[i]}_{valid_chain_ids[j]}"
										interface_group = complex_group.create_group(pair_id)
										
										# Store interface metadata
										interface_group.attrs['chain1'] = valid_chain_ids[i]
										interface_group.attrs['chain2'] = valid_chain_ids[j]
										interface_group.attrs['num_contacts'] = hetero_data['res', 'contactPointsComplex', 'res'].edge_index.shape[1]
										
										# Store node features (if any)
										if any(hetero_data[nt].x is not None for nt in hetero_data.node_types):
											node_group = interface_group.create_group('node')
											for node_type in hetero_data.node_types:
												if hetero_data[node_type].x is not None:
													type_group = node_group.create_group(node_type)
													type_group.create_dataset('x', data=hetero_data[node_type].x.numpy())
										
										# Store edge features
										edge_group = interface_group.create_group('edge')
										for edge_type in hetero_data.edge_types:
											# Format edge type for storage
											edge_name = f"{edge_type[0]}_{edge_type[1]}_{edge_type[2]}"
											type_group = edge_group.create_group(edge_name)
											
											if hetero_data[edge_type].edge_index is not None:
												type_group.create_dataset('edge_index', data=hetero_data[edge_type].edge_index.numpy())
											
											if hasattr(hetero_data[edge_type], 'edge_attr') and hetero_data[edge_type].edge_attr is not None:
												type_group.create_dataset('edge_attr', data=hetero_data[edge_type].edge_attr.numpy())
								except Exception as e:
									if verbose:
										print(f"Error processing interface between chains {i} and {j} in {pdbfile}: {str(e)}")
										traceback.print_exc()
					
				except Exception as e:
					print(f"Error processing PDB file {pdbfile}: {str(e)}")
					if verbose:
						traceback.print_exc()



_PDB2PYG_WORKER = None
_PDB2PYG_KWARGS = None


def _init_pdb2pyg_worker(aapropcsv, kwargs):
	global _PDB2PYG_WORKER, _PDB2PYG_KWARGS
	_PDB2PYG_WORKER = PDB2PyG(aapropcsv=aapropcsv)
	_PDB2PYG_KWARGS = kwargs or {}


def _process_pdb_worker(pdb_file):
	global _PDB2PYG_WORKER, _PDB2PYG_KWARGS
	try:
		hetero_data = _PDB2PYG_WORKER.struct2pyg(pdb_file, **_PDB2PYG_KWARGS)
		return (hetero_data, pdb_file, None)
	except Exception:
		return (None, pdb_file, traceback.format_exc())


def _process_pdb_worker_queue(pdb_file, aapropcsv, kwargs, result_queue):
	try:
		converter = PDB2PyG(aapropcsv=aapropcsv)
		hetero_data = converter.struct2pyg(pdb_file, **(kwargs or {}))
		result_queue.put((pdb_file, hetero_data, None))
	except Exception:
		result_queue.put((pdb_file, None, traceback.format_exc()))

class ComplexDataset(Dataset):
	"""
	Dataset for protein complexes with multiple chains.
	
	This dataset loads multi-chain protein structures from an HDF5 file,
	where each structure contains individual chain graphs and chain-chain
	interaction graphs.
	
	Args:
		h5dataset: Path to HDF5 file or an open HDF5 file object containing complex data
		combined_graph: If True, returns a single combined heterogeneous graph for the entire complex
	"""
	def __init__(self, h5dataset, combined_graph=False):
		super().__init__()
		self.h5dataset = h5dataset
		self.combined_graph = combined_graph

		if isinstance(h5dataset, str):
			self.h5dataset = h5py.File(h5dataset, 'r')
			
		self.structlist = list(self.h5dataset['structs'].keys())
	
	def __len__(self):
		return len(self.structlist)

	def __getitem__(self, idx):
		# Handle index by string (PDB ID) or integer
		if isinstance(idx, str):
			structure_id = idx
			f = self.h5dataset['structs'][idx]
		else:
			structure_id = self.structlist[int(idx)]
			f = self.h5dataset['structs'][structure_id]
		
		# Load individual chain graphs
		chaindata = {}
		chains = [c for c in f['chains'].keys()]
		
		for chain in chains:
			hetero_data = HeteroData()        
			hetero_data.identifier = f"{structure_id}_{chain}"
			
			# Load node features
			if 'node' in f['chains'][chain].keys():
				for node_type in f['chains'][chain]['node'].keys():
					node_group = f['chains'][chain]['node'][node_type]
					if 'x' in node_group.keys():
						hetero_data[node_type].x = torch.tensor(node_group['x'][:])
			
			# Load edge data
			if 'edge' in f['chains'][chain].keys():
				for edge_name in f['chains'][chain]['edge'].keys():
					edge_group = f['chains'][chain]['edge'][edge_name]
					src_type, link_type, dst_type = edge_name.split('_')
					edge_type = (src_type, link_type, dst_type)
					
					if 'edge_index' in edge_group.keys():
						hetero_data[edge_type].edge_index = torch.tensor(edge_group['edge_index'][:])
					
					if 'edge_attr' in edge_group.keys():
						hetero_data[edge_type].edge_attr = torch.tensor(edge_group['edge_attr'][:])
			
			# Store chain metadata
			hetero_data.chain_id = chain
			chaindata[chain] = hetero_data
		
		# Load chain-chain interaction data (complex interfaces)
		pairdata = {}
		if 'complex' in f:
			pairs = [c for c in f['complex'].keys()]
			
			for pair in pairs:
				hetero_data = HeteroData()        
				hetero_data.identifier = f"{structure_id}_{pair}"
				chain1, chain2 = pair.split('_')
				hetero_data.chain_ids = (chain1, chain2)
				
				if 'node' in f['complex'][pair].keys():
					for node_type in f['complex'][pair]['node'].keys():
						node_group = f['complex'][pair]['node'][node_type]
						if 'x' in node_group.keys():
							hetero_data[node_type].x = torch.tensor(node_group['x'][:])
				
				if 'edge' in f['complex'][pair].keys():
					for edge_name in f['complex'][pair]['edge'].keys():
						edge_group = f['complex'][pair]['edge'][edge_name]
						src_type, link_type, dst_type = edge_name.split('_')
						edge_type = (src_type, link_type, dst_type)
						
						if 'edge_index' in edge_group.keys():
							hetero_data[edge_type].edge_index = torch.tensor(edge_group['edge_index'][:])
						
						if 'edge_attr' in edge_group.keys():
							hetero_data[edge_type].edge_attr = torch.tensor(edge_group['edge_attr'][:])
				
				pairdata[pair] = hetero_data
		
		# If combined_graph is True, merge all chains and interactions into a single graph
		if self.combined_graph:
			return self._create_combined_graph(structure_id, chaindata, pairdata)
		
		# Otherwise, return separate chain and interaction graphs
		return {
			'structure_id': structure_id,
			'chains': chaindata,
			'interfaces': pairdata
		}
	
	def _create_combined_graph(self, structure_id, chaindata, pairdata):
		"""
		Create a single combined graph for the entire complex.
		
		Args:
			structure_id: PDB ID or other identifier for the structure
			chaindata: Dictionary of chain graphs
			pairdata: Dictionary of interface graphs
			
		Returns:
			A single HeteroData object representing the entire complex
		"""
		combined_graph = HeteroData()
		combined_graph.identifier = structure_id
		
		# Track node offsets for each chain to adjust edge indices
		node_offsets = {}
		current_offset = 0
		
		# First, combine all node features
		for chain_id, chain_graph in chaindata.items():
			for node_type in chain_graph.node_types:
				# Initialize features for this node type if not present
				if node_type not in combined_graph.node_types:
					combined_graph[node_type].x = chain_graph[node_type].x
				else:
					combined_graph[node_type].x = torch.cat(
						[combined_graph[node_type].x, chain_graph[node_type].x], dim=0
					)
				
				# Store the offset for this chain's nodes
				if node_type not in node_offsets:
					node_offsets[node_type] = {}
				node_offsets[node_type][chain_id] = current_offset
				current_offset += chain_graph[node_type].x.shape[0]
		
		# Then, combine all intra-chain edges
		for chain_id, chain_graph in chaindata.items():
			for edge_type in chain_graph.edge_types:
				src_type, link_type, dst_type = edge_type
				
				# Adjust edge indices based on offsets
				edge_index = chain_graph[edge_type].edge_index.clone()
				edge_index[0, :] += node_offsets[src_type][chain_id]
				edge_index[1, :] += node_offsets[dst_type][chain_id]
				
				# Create or append edge data
				if edge_type not in combined_graph.edge_types:
					combined_graph[edge_type].edge_index = edge_index
					if hasattr(chain_graph[edge_type], 'edge_attr'):
						combined_graph[edge_type].edge_attr = chain_graph[edge_type].edge_attr
				else:
					combined_graph[edge_type].edge_index = torch.cat(
						[combined_graph[edge_type].edge_index, edge_index], dim=1
					)
					if hasattr(chain_graph[edge_type], 'edge_attr') and hasattr(combined_graph[edge_type], 'edge_attr'):
						combined_graph[edge_type].edge_attr = torch.cat(
							[combined_graph[edge_type].edge_attr, chain_graph[edge_type].edge_attr], dim=0
						)
		
		# Finally, add inter-chain edges
		for pair_id, pair_graph in pairdata.items():
			for edge_type in pair_graph.edge_types:
				src_type, link_type, dst_type = edge_type
				
				# Get the chain IDs
				chain1, chain2 = pair_id.split('_')
				
				# Adjust edge indices based on offsets
				edge_index = pair_graph[edge_type].edge_index.clone()
				# This assumes interface edges always go from chain1 to chain2
				edge_index[0, :] += node_offsets[src_type][chain1]
				edge_index[1, :] += node_offsets[dst_type][chain2]
				
				# Create a special edge type for inter-chain interactions
				inter_edge_type = (src_type, f"{link_type}_interface", dst_type)
				
				if inter_edge_type not in combined_graph.edge_types:
					combined_graph[inter_edge_type].edge_index = edge_index
					if hasattr(pair_graph[edge_type], 'edge_attr'):
						combined_graph[inter_edge_type].edge_attr = pair_graph[edge_type].edge_attr
				else:
					combined_graph[inter_edge_type].edge_index = torch.cat(
						[combined_graph[inter_edge_type].edge_index, edge_index], dim=1
					)
					if hasattr(pair_graph[edge_type], 'edge_attr') and hasattr(combined_graph[inter_edge_type], 'edge_attr'):
						combined_graph[inter_edge_type].edge_attr = torch.cat(
							[combined_graph[inter_edge_type].edge_attr, pair_graph[edge_type].edge_attr], dim=0
						)
		
		# Add metadata about chains
		combined_graph.chains = list(chaindata.keys())
		combined_graph.num_chains = len(combined_graph.chains)
		
		return combined_graph

class StructureDataset(Dataset):
	def __init__(self, h5dataset  ):
		super().__init__()
		#keys should be the structures


		self.h5dataset = h5dataset

		if type(h5dataset) == str:
			self._h5path = h5dataset
			self.h5dataset = h5py.File(h5dataset, 'r')
			self._handle_pid = os.getpid()
		else:
			self._h5path = None
		self.structlist = list(self.h5dataset['structs'].keys())

	def _ensure_worker_handle(self):
		# HDF5 handles are not fork-safe: forked DataLoader workers inherit a
		# shared file handle that corrupts/crashes on concurrent reads. Reopen
		# the file once per worker process instead.
		if self._h5path is not None and getattr(self, '_handle_pid', None) != os.getpid():
			try:
				self.h5dataset.close()
			except Exception:
				pass
			self.h5dataset = h5py.File(self._h5path, 'r')
			self._handle_pid = os.getpid()

	def __iter__(self):
		for idx in range(len(self)):
			yield self[idx]

	def __len__(self):
		return len(self.structlist)

	def __getitem__(self, idx):
		self._ensure_worker_handle()
		if type(idx) == str:
			f = self.h5dataset['structs'][idx]
		else:
			f = self.h5dataset['structs'][self.structlist[int(idx)]]
		#else:
		#	raise 'use a structure filename or integer'
		data = {}
		hetero_data = HeteroData()
		
		if type (idx) == int:
			hetero_data.identifier = self.structlist[idx]
		else:
			hetero_data.identifier = idx

		if 'node' in f.keys():
			for node_type in f['node'].keys():
				node_group = f['node'][node_type]
				# Assuming 'x' exists
				if 'x' in node_group.keys():
					hetero_data[node_type].x = torch.tensor(node_group['x'][:])
		# Edge data
		if 'edge' in f.keys():
			for edge_name in f['edge'].keys():
				edge_group = f['edge'][edge_name]
				src_type, link_type, dst_type = edge_name.split('_')
				edge_type = (src_type, link_type, dst_type)
				# Assuming 'edge_index' exists
				if 'edge_index' in edge_group.keys():
					hetero_data[edge_type].edge_index = torch.tensor(edge_group['edge_index'][:])
				
				# If there are edge attributes, load them too
				if 'edge_attr' in edge_group.keys():
					hetero_data[edge_type].edge_attr = torch.tensor(edge_group['edge_attr'][:])
		#return pytorch geometric heterograph
		return hetero_data
