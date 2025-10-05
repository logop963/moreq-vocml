from datasets import load_dataset
import pandas as pd

def load_data():
    # Define the huggingface repo to pull from
    hugging_repo = 'logop963/moreq'

    # Load all of the necessary datasets, and convert into pd.dataframes
    og_om_dataset = load_dataset(hugging_repo, data_files='G1_OM.csv')
    og_om_frame = og_om_dataset['train'].to_pandas()
    og_rec_dataset = load_dataset(hugging_repo, data_files='G1_REC.csv')
    og_rec_frame = og_rec_dataset['train'].to_pandas()
    rec_dataset = load_dataset(hugging_repo, data_files='G2_XTB_REC.csv')
    rec_frame = rec_dataset['train'].to_pandas()
    voc_dataset = load_dataset(hugging_repo, data_files='G2_XTB_OM.csv')
    voc_frame = voc_dataset['train'].to_pandas()
    dm_dataset = load_dataset(hugging_repo, data_files='G2_XTB_DM.csv')
    dm_frame = dm_dataset['train'].to_pandas()
    g3_bd_dataset = load_dataset(hugging_repo, data_files='G3_VASP_BD.csv')
    g3_bd_frame = g3_bd_dataset['train'].to_pandas()
    g3_cplx_dataset = load_dataset(hugging_repo, data_files='G3_VASP_CPLX.csv')
    g3_cplx_frame = g3_cplx_dataset['train'].to_pandas()

    # Need to create a mapping to add RG as a feature
    rg_dict = og_rec_frame['RG'].to_dict()
    shifted_dict = {k + 1: v for k, v in rg_dict.items()}

    # Define matrix columns to remove, for doing simple regression, can't use the matrix elements
    g2_matrix_columns_to_remove = ['Unnamed: 0']
    g3_matrix_columns_to_remove = ['Unnamed: 0']
    
    # Find best candidates indices from G2 that are used in G3. G3 samples are the DM made of REC and OM that has the lowest eBIND
    chosen_candidates = dm_frame.groupby(['REC', 'OM'])['eBIND'].idxmin() # This accomplishes that selection criterion using that assumption

    # (1) Copy the frame to prevent permuting the base data
    dm = dm_frame.copy()
    # Create a unified index from the values, to prevent index collisions from data inhomogenity between G2 and G3
    dm['unified_index'] = dm_frame.loc[chosen_candidates][['REC', 'OM', 'DM']].apply(
    lambda row: f"{row['REC']}_{row['OM']}_{row['DM']}", axis=1)
    # Use the unified index and drop the indexing and matrix elements
    dm = dm.loc[chosen_candidates].drop(g2_matrix_columns_to_remove, axis=1).set_index('unified_index')

    # (2) Copy the frame to prevent permuting the base data
    rec = rec_frame.copy()
    # Use the mapping created above to create the RG feature in the REC dataset
    rec['RG'] = rec_frame['REC'].map(shifted_dict)
    # Continue by creating unified index and dropping necessary columns
    rec['unified_index'] = rec_frame.loc[chosen_candidates][['REC', 'OM', 'DM']].apply(
    lambda row: f"{row['REC']}_{row['OM']}_{row['DM']}", axis=1)
    rec = rec.loc[chosen_candidates].drop(g2_matrix_columns_to_remove, axis=1).set_index('unified_index')

    # Use (1)
    om = voc_frame.copy()
    om['unified_index'] = voc_frame.loc[chosen_candidates][['REC', 'OM', 'DM']].apply(
    lambda row: f"{row['REC']}_{row['OM']}_{row['DM']}", axis=1)
    om = om.loc[chosen_candidates].drop(g2_matrix_columns_to_remove, axis=1).set_index('unified_index')

    # (3) BD and CPLX do not share the same columns so do iterative removal of the intersection of CPLX and BD columns w/ if statement and follow (1)
    bd = g3_bd_frame.copy()
    bd['unified_index'] = g3_bd_frame[['REC', 'OM', 'DM']].apply(lambda row: f"{row['REC']}_{row['OM']}_{row['DM']}", axis=1)
    bd = bd.drop('baDCHG', axis=1)
    for col in g3_matrix_columns_to_remove:
        if col in bd.columns:
            bd = bd.drop(col, axis=1)
    bd = bd.set_index('unified_index')

    # Use (1)
    cplx = g3_cplx_frame.copy()
    cplx['unified_index'] = g3_cplx_frame[['REC', 'OM', 'DM']].apply(
    lambda row: f"{row['REC']}_{row['OM']}_{row['DM']}", axis=1)
    cplx = cplx.drop(g3_matrix_columns_to_remove, axis=1).set_index('unified_index')

    # Change column namespace to prevent overlap when concatentating dataframes downstream
    dm.columns = [f'DM_{col}' for col in dm.copy().columns]
    rec.columns = [f'REC_{col}' for col in rec.copy().columns]
    om.columns = [f'OM_{col}' for col in om.copy().columns]
    bd.columns = [f'BD_{col}' for col in bd.copy().columns]
    cplx.columns = [f'CPLX_{col}' for col in cplx.copy().columns]
    
    # Concatenate dfs
    final_df = pd.concat([dm, rec, om, bd, cplx], axis=1)
    
    final_df = final_df[sorted(final_df.columns)]
    # For each dataset, create the composite key
    for name, frame in {
        "dm": dm_frame,
        "rec": rec_frame,
        "om": voc_frame,
        "bd": g3_bd_frame,
        "cplx": g3_cplx_frame,
    }.items():
        frame["combo"] = frame[["REC", "OM", "DM"]].astype(str).agg("_".join, axis=1)
        print(name, frame["combo"].nunique(), len(frame["combo"]))
    set_dm   = set(dm_frame["combo"])
    set_bd   = set(g3_bd_frame["combo"])
    set_cplx = set(g3_cplx_frame["combo"])

    print("DM ⊆ BD?", set_dm.issubset(set_bd))
    print("DM ⊆ CPLX?", set_dm.issubset(set_cplx))
    print("Intersection BD & CPLX", len(set_bd & set_cplx))


    return final_df

def load_dataframes():
    from datasets import load_dataset
    hugging_repo = 'logop963/moreq'
    # Load all of the necessary datasets, and convert into pd.dataframes
    og_om_dataset = load_dataset(hugging_repo, data_files='G1_OM.csv')
    og_om_frame = og_om_dataset['train'].to_pandas()
    og_rec_dataset = load_dataset(hugging_repo, data_files='G1_REC.csv')
    og_rec_frame = og_rec_dataset['train'].to_pandas()
    rec_dataset = load_dataset(hugging_repo, data_files='G2_XTB_REC.csv')
    rec_frame = rec_dataset['train'].to_pandas()
    voc_dataset = load_dataset(hugging_repo, data_files='G2_XTB_OM.csv')
    voc_frame = voc_dataset['train'].to_pandas()
    dm_dataset = load_dataset(hugging_repo, data_files='G2_XTB_DM.csv')
    dm_frame = dm_dataset['train'].to_pandas()
    g3_bd_dataset = load_dataset(hugging_repo, data_files='G3_VASP_BD.csv')
    g3_bd_frame = g3_bd_dataset['train'].to_pandas()
    g3_cplx_dataset = load_dataset(hugging_repo, data_files='G3_VASP_CPLX.csv')
    g3_cplx_frame = g3_cplx_dataset['train'].to_pandas()
    return {
        "g1-voc": og_om_frame,
        "g1-or": og_rec_frame,
        "g2-voc": voc_frame,
        "g2-or": rec_frame,
        "g2-dm": dm_frame,
        "g3-bd": g3_bd_frame,
        "g3-cplx": g3_cplx_frame
    }

if __name__ == '__main__':
    load_data().to_csv('final_datav2.csv')