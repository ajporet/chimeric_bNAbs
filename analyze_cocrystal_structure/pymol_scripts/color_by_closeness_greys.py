from pymol import cmd
from collections import defaultdict
import math

def get_magma_color(norm_dist):
    """Magma colormap: black → purple → red → orange → yellow"""
    magma_colors = [
(0.1, 0.1, 0.1),
(0.2, 0.2, 0.2),
(.5, .5, .5),
(0.8, 0.8, 0.8),
(0.9, 0.9, 0.9)    ]
    

    
    norm_dist = max(0.0, min(norm_dist, 1.0))
    num_colors = len(magma_colors)
    idx = norm_dist * (num_colors - 1)
    lower_idx = int(idx)
    upper_idx = min(lower_idx + 1, num_colors - 1)
    t = idx - lower_idx
    
    r = magma_colors[lower_idx][0] * (1 - t) + magma_colors[upper_idx][0] * t
    g = magma_colors[lower_idx][1] * (1 - t) + magma_colors[upper_idx][1] * t
    b = magma_colors[lower_idx][2] * (1 - t) + magma_colors[upper_idx][2] * t
    
    return r, g, b
    
    
def color_by_closeness(sel1, sel2, thresh_high, thresh_low):
    """
    @param sel1: PyMOL selection (antigen)
    @param sel2: PyMOL selection (antibody)
    @param thresh: distance threshold in Angstroms
    """

    model1 = cmd.get_model(sel1)
    model2 = cmd.get_model(sel2)
    thresh_high = float(thresh_high)
    thresh_low = float(thresh_low)
    
    residues_sel1 = defaultdict(list)
    min_dist_hold = defaultdict(lambda: float('inf'))

    # Group atoms by residue in sel1
    for atom in model1.atom:
        key = (atom.chain, atom.resi, atom.resn)
        residues_sel1[key].append(atom)

    # For each residue in sel1, find minimum distance to ANY atom in sel2
    for res_key1, atoms1 in residues_sel1.items():
        
        # Find minimum distance from this residue to any atom in sel2
        for atom1 in atoms1:
            for atom2 in model2.atom:  # <-- FIX: iterate model2.atom directly
                dx = atom1.coord[0] - atom2.coord[0]
                dy = atom1.coord[1] - atom2.coord[1]
                dz = atom1.coord[2] - atom2.coord[2]
                dist = math.sqrt(dx*dx + dy*dy + dz*dz)
                
                # Keep track of minimum for this residue
                if dist < min_dist_hold[res_key1]:
                    min_dist_hold[res_key1] = dist
                
    
    #true_min = min(min_dist_hold.values())
    # Now color residues within threshold
    colored_residues = {}
    for res_key1, min_absolute in min_dist_hold.items():  # <-- FIX: added colon
        
        chain1, resi1, resn1 = res_key1
        
        # Only color if within threshold
        if min_absolute <= thresh_high:
            # Normalize distance to 0-1 (0=close, 1=far/at threshold)
            if chain1 not in colored_residues.keys():
                colored_residues[chain1]=[resi1]
            else: 
                colored_residues[chain1].append(resi1)            
            
            if min_absolute<=thresh_low:
                 r, g, b = get_magma_color(0)
            else:
                norm_dist = min((min_absolute-thresh_low) / (thresh_high-thresh_low), 1.0)
            
                # Interpolate RGB: blue (0,0,1) → white (1,1,1)
                # norm_dist=0 (close) -> (0,0,1) blue
                # norm_dist=1 (far) -> (1,1,1) white
                # r = norm_dist  # <-- FIX: was "1-2*norm_dist" which goes negative
                # g = norm_dist
                # b = 1.0
                r, g, b = get_magma_color(norm_dist)
            
            
            # Convert to hex and apply
            hex_color = f"0x{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"
            cmd.color(hex_color, f"resi {resi1} and chain {chain1}")
            
            print(f"Colored {resn1} {chain1}:{resi1} (dist={min_absolute:.2f}Å) -> {hex_color}")

    col_res_str = []
    for k, v in colored_residues.items():
        resi_i = "+".join(v)
        col_res_str.append(f"(chain {k} and resi {resi_i})")
    cmd.select('colored_ag_res', " or ".join(col_res_str))
    
    #### Write to a CSV file the distance and the residue 
    # with open("output.csv", "w") as f:
    #
    # for res_key1, min_absolute in min_dist_hold.items():  # <-- FIX: added colon
    #     chain1, resi1, resn1 = res_key1
    #         f.write("Model,Chain,ResName,ResID,BFactor\n")  # Header
    #         for entry in stored.data:
    #             f.write(",".join(map(str, entry)) + "\n")
        

cmd.extend("color_by_closeness", color_by_closeness)

# from pymol import cmd
# from collections import defaultdict
# import math
#
# def color_by_closeness( sel1, sel2 , thresh):
#
#         """
#         @param sel1: First PyMol selection with N-atoms - should be antigen
#         @param sel2: Second PyMol selection with N-atoms - should be antibody
#         @param thresh: threshold of which one will color atoms at or closer
#
#         """
#
#             results = []
#         min_dist_hold = defaultdict(list)
#         residues_sel1 = defaultdict(list)
#         residues_sel2 = defaultdict(list)
#
#         for atom in sel1.atom:
#             key = (atom.chain, atom.resi, atom.resn)
#             residues_sel1[key].append(atom)
#
#         for atom in sel2.atom:
#             key = (atom.chain, atom.resi, atom.resn)
#             residues_sel2[key].append(atom)
#
#
#         # For each residue in sel1, find min distance to sel2
#         for res_key1, atoms1 in residues_sel1.items():
#             for res_key2, atoms2 in residues_sel2.items():
#
#             chain1, resi1, resn1 = res_key1
#             chain2, resi2, resn2 = res_key2
#
#             min_dist = float('inf')
#
#             # Compare to all atoms in sel2
#             for atom1 in atoms1:
#                 for atom2 in atoms2.atom:
#                     dx = atom1.coord[0] - atom2.coord[0]
#                     dy = atom1.coord[1] - atom2.coord[1]
#                     dz = atom1.coord[2] - atom2.coord[2]
#                     dist = math.sqrt(dx*dx + dy*dy + dz*dz)
#
#                     if dist < min_dist:
#                         min_dist = dist
#             if min_dist<=thresh:
#                 results.append({
#                     "chain": chain1,
#                     "resid": resi1,
#                     "resname": resn1,
#                     "min_distance": min_dist
#                 })
#
#                 if res_key1 not in min_dist_hold.keys():
#                     min_dist_hold[res_key1] = min_dist
#                 elif min_dist_hold[res_key1]>=min_dist:
#                     min_dist_hold[res_key1]= min_dist
#
#         for res_key1,min_absolute in min_dist_hold.items()
#
#             chain1, resi1, resn1 = res_key1
#             norm_dist = min(min_absolute / thresh, 1.0)
#
#             # Interpolate RGB: blue (0,0,1) → white (1,1,1)
#             # Blue to white
#             r = 1-2 * norm_dist
#             g = 1-2 * norm_dist
#             b = 1.0
#
#             # Convert to hex and apply
#             hex_color = f"0x{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"
#             cmd.color(hex_color, f"resi {resi1} and chain {chain1}")
#
#