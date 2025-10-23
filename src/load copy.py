import pandas as pd
import numpy as np
import librosa
import matplotlib.pyplot as plt; plt.style.use('/home/hugo/Thèse/styles.mplstyle')
import matplotlib as mpl
import scipy.stats

from features import LTAS
# from identification.src.features import LTAS

def std(group):
    group = np.vstack(group)
    std = np.std(group, axis=0)
    return std

sr = 10000
n_fft = 1024
order = 150

violins = [
    {
        "admittance": "data/raw/strad3d/ImpactHammerTests/Impact Hammer WAV files/Plowden each mic collapsed 48k-1.wav",
        "sound": "data/raw/strad3d/PlowdenScale.mp3",
        "name": "Plowden",
    },
    {
        "admittance": "data/raw/strad3d/ImpactHammerTests/Impact Hammer WAV files/Willmotte each mic collapsed 48k.wav",
        "sound": "data/raw/strad3d/WilmotteScale.mp3",
        "name": "Wilmotte"
    },
    {
        "admittance": "data/raw/strad3d/ImpactHammerTests/Impact Hammer WAV files/Titian each mic collapsed 48k-1.wav",
        "sound": "data/raw/strad3d/TitianScale.mp3",
        "name": "Titian"
    }
]

data = []
for violin in violins:
    audio, _ = librosa.load(violin['admittance'], sr=sr)
    audio   /= audio.max()
    f       = np.linspace(0, sr//2, n_fft//2+1)
    admittance    = LTAS(audio, n_fft, n_fft//2)
    admittance    = 10 * np.log(admittance)
    # admittance = scipy.fftpack.dct(admittance, norm='ortho')
    # admittance[order:] = 0
    # admittance = scipy.fftpack.idct(admittance,norm='ortho')
    data.append({
        'type': 'admittance',
        'data': admittance,
        'violin': violin['name'],
        'f': f,
    })
    
    audio, _ = librosa.load(violin['sound'], sr=sr)
    audio   /= audio.max()
    f        = np.linspace(0, sr//2, n_fft//2+1)
    sound    = LTAS(audio, n_fft, n_fft//2)
    sound    = 10 * np.log(sound) 
    # sound = scipy.fftpack.dct(sound, norm='ortho')
    # sound[order:] = 0
    # sound = scipy.fftpack.idct(sound,norm='ortho')
    data.append({
        'type': 'sound',
        'data': sound,
        'violin': violin['name'],
        'f': f,
    })
    
data = pd.DataFrame(data)

stats = data.groupby(['violin', 'type'], as_index=False).agg(['mean', std])

admittances = stats[stats.type == 'admittance']['data', 'mean']
sounds = stats[stats.type == 'sound']['data', 'mean']

mask = (f > 500) & (f < 4000)

pearson_dist_matrix = np.zeros((3, 3))
for i in range(admittances.shape[0]):
    for j in range(sounds.shape[0]):
        corr, _ = scipy.stats.pearsonr(admittances.iloc[i][mask], sounds.iloc[j][mask])
        # corr = np.corrcoef(admittances[i], sounds[j])[0,1]
        pearson_dist_matrix[i, j] = 1 - corr

print(pearson_dist_matrix)

fig, ax = plt.subplots(2, 1)
for i, row in stats.iterrows():
    axis = 0 if (row.type.values == 'admittance') else 1
    ax[axis].plot(row['f', 'mean'], row['data', 'mean'])
    
    ax[axis].fill_between(
        row['f', 'mean'],
        row['data', 'mean'] + row['data', 'std'],
        row['data', 'mean'] - row['data', 'std'],
        alpha=.2
    )

plt.show()