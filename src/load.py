import pandas as pd
import numpy as np
import librosa
import matplotlib.pyplot as plt; plt.style.use('/home/hugo/Thèse/styles.mplstyle')
import matplotlib as mpl
import scipy.stats
import glob

from features import LTAS, LTAS_stft

def std(group):
    group = np.vstack(group)
    std = np.std(group, axis=0)
    return std

sr = 10000
n_fft = 4096
# n_fft = 4096
order = 4096

VIOLINS = {
    'A': 'Klimke',
    'B': 'Levaggi',
    'C': 'Stoppani'
}

def envelope(Y):
    X = scipy.fftpack.dct(Y, norm='ortho')
    X[order:] = 0
    return scipy.fftpack.idct(X, norm='ortho')

# Sounds
df = pd.read_pickle('../identification/data/processed/dataset_cnsm.pkl')
df = df[(df.extract == 'gamme') & df.violin.isin(['A', 'B', 'C'])]

data = []
for i, row in df.iterrows():
    audio, sr = librosa.load(
        row.file, 
        offset=row.start, 
        duration=row.end - row.start, 
        sr=sr
    )
    audio   /= audio.max()
    f       = np.linspace(0, sr//2, n_fft//2+1)
    sound    = LTAS_stft(audio, n_fft, n_fft//2)
    sound    = 10 * np.log(sound)
    sound    = envelope(sound)
    data.append({
        'type': 'sound',
        'data': sound,
        'violin': VIOLINS[row['violin']],
        'f': f,
    })

# for i, violin in enumerate(['Klimke', 'Levaggi', 'Stoppani']):
#     directory = f"data/raw/MesuresRayonnement/{violin}_PhDHugo"
#     files = glob.glob(f'{directory}/**/*H_00*_00*.wav', recursive=True)
#     for file in files:
#         audio, _ = librosa.load(file, sr=sr)
#         audio   /= audio.max()
#         f       = np.linspace(0, sr//2, n_fft//2+1)
#         ltas    = LTAS(audio, n_fft, n_fft//2)
#         ltas    = 10 * np.log(ltas)
#         # ltas    -= ltas.max()
#         data.append({
#             'violin': violin,
#             'type': 'admittance_wav',
#             'f': f,
#             'data': ltas
#         })

# for i, violin in enumerate(['Klimke', 'Levaggi', 'Stoppani']):
#     directory = f"data/raw/MesuresRayonnement/{violin}_PhDHugo"
#     files = glob.glob(f'{directory}/**/csv/*[!H HV_Real][!V HV_Real] HV_Real.tsv', recursive=True) + glob.glob(f'{directory}/**/csv/*[!H HV_Real][!V HV_Real] VH_Real.tsv', recursive=True)
#     for file in files:
#         frf = pd.read_csv(file, sep='\t', decimal=',')
#         f = frf['freq (Hz)'].to_numpy()
#         # Y = frf.real + 1j * frf.complex
#         Y = frf.magnitude
#         ltas    = 10 * np.log(np.abs(Y.to_numpy()))
#         ltas    = envelope(ltas)
#         # # ltas    -= ltas.max()
#         data.append({
#             'violin': violin,
#             'type': 'admittance_real',
#             'f': f,
#             'data': ltas
#         })

for i, violin in enumerate(['Klimke', 'Levaggi', 'Stoppani']):
    directory = f"data/raw/MesuresRayonnement/{violin}_PhDHugo"
    files = glob.glob(f'{directory}/**/csv/*[!H HV_Cplx][!V HV_Cplx] HV_Cplx.tsv', recursive=True) + glob.glob(f'{directory}/**/csv/*[!H HV_Cplx][!V HV_Cplx] VH_Cplx.tsv', recursive=True)
    # files = glob.glob(f'{directory}/**/csv/*[!H HV_Real][!V HV_Real] HV_Real.tsv', recursive=True) + glob.glob(f'{directory}/**/csv/*[!H HV_Real][!V HV_Real] VH_Real.tsv', recursive=True)
    for file in files:
        frf = pd.read_csv(file, sep='\t', decimal=',')
        f = frf['freq (Hz)'].to_numpy()
        f       = np.linspace(0, sr//2, n_fft//2+1)
        Y = frf.real + 1j * frf.complex
        y = np.fft.irfft(Y)
        y = librosa.resample(y, orig_sr=48000, target_sr=sr)
        Y = librosa.stft(y=y, n_fft=n_fft, hop_length=n_fft//2)
        Y = np.abs(Y)**2
        Y = np.mean(Y, axis=1)
        ltas    = 10 * np.log(np.abs(Y))
        ltas    = envelope(ltas)
        # # ltas    -= ltas.max()
        data.append({
            'violin': violin,
            'type': 'admittance_complex',
            'f': f,
            'data': ltas
        })
    
data = pd.DataFrame(data)

stats = data.groupby(['violin', 'type'], as_index=False).agg(['mean', std])

mask = (f > 200) & (f < 5000)

admittances = stats[stats.type == 'admittance_complex']['data', 'mean']
sounds = stats[stats.type == 'sound']['data', 'mean']

pearson_dist_matrix = np.zeros((3, 3))
for i in range(admittances.shape[0]):
    for j in range(sounds.shape[0]):
        # corr, _ = scipy.stats.pearsonr(admittances.iloc[i][mask], sounds.iloc[j][mask])
        corr = np.corrcoef(admittances.iloc[i][mask], sounds.iloc[j][mask])[0,1]
        pearson_dist_matrix[i, j] = 1 - corr

print(pearson_dist_matrix)

measure_types = set(stats.type)
fig, ax = plt.subplots(len(measure_types), 1)
for i, measure_type in enumerate(measure_types):
    print(measure_type)
    for j, row in stats[stats.type == measure_type].iterrows():
        mask = (row['f', 'mean'] > 800) & (row['f', 'mean'] < 3000)
        ax[i].plot(row['f', 'mean'][mask], row['data', 'mean'][mask])
    
        ax[i].fill_between(
            row['f', 'mean'][mask],
            row['data', 'mean'][mask] + row['data', 'std'][mask],
            row['data', 'mean'][mask] - row['data', 'std'][mask],
            alpha=.2
        )
plt.show()
# fig, ax = plt.subplots(2, 1)
# for i, row in stats.iterrows():
#     # mask = (row['f', 'mean'] > 200) & (row['f', 'mean'] < 2000)
#     axis = 0 if (row.type.values == 'admittance') else 1
#     ax[axis].plot(row['f', 'mean'][mask], row['data', 'mean'][mask])
    
#     ax[axis].fill_between(
#         row['f', 'mean'][mask],
#         row['data', 'mean'][mask] + row['data', 'std'][mask],
#         row['data', 'mean'][mask] - row['data', 'std'][mask],
#         alpha=.2
#     )

# plt.show()