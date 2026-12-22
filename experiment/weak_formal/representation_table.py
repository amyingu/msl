"""Paper table of ARI with no oracle count or modality labels."""
from experiment.weak_formal.discovery import OUT, PANELS, read_csv

NAMES = dict(input_stats='Input statistics',input_distance='Input-statistic distances',
             channel_stats='Per-channel statistics',initial='Initial weights',weights='Trained weights',
             update='Weight changes',latent_mean='Mean embedding',centroids='Class centroids',
             fingerprint='Class-centroid distances')


def main():
    rows = read_csv(OUT/'representation_summary.csv')
    raw = read_csv(OUT/'representations.csv')
    assert len(raw)==570
    assert all(r['exact']=='1' for r in raw if r['representation']=='archived')
    assert len(read_csv(OUT/'representation_sources.csv'))==10
    table = [r'\begin{tabular}{lrrrrrr}',r'\hline',
             r' & \multicolumn{3}{c}{K-means} & \multicolumn{3}{c}{Ward} \\',
             r'Representation & PAMAP2 & DSADS & CREMA-D & PAMAP2 & DSADS & CREMA-D \\',r'\hline']
    for k,label in NAMES.items():
        cells = []
        for method in ('kmeans_sil','ward_sil'):
            for ds,n in PANELS.items():
                values = [r for r in rows if (r['dataset'],r['method'],r['representation'])==(ds,method,k)]
                if k=='channel_stats' and ds=='cremad':
                    cells.append('--')
                    continue
                assert len(values)==1 and int(values[0]['n'])==3*n
                cells.append(f"{float(values[0]['ari']):z.3f}")
        table.append(' & '.join([label]+cells)+r' \\')
    (OUT/'representations.tex').write_text('\n'.join(table+[r'\hline',r'\end{tabular}','']))


if __name__=='__main__':
    main()
