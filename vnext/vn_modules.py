"""Shared functional-module annotation for the Funk essential-gene library."""
import re, csv, collections

PATTERNS = [
    ('40S/60S ribosome',      r'^RP[LS]\d+[A-Z]?\d*$|^RPSA$|^FAU$|^UBA52$'),
    ('proteasome',            r'^PSM[ABCDEFG]\d+$|^POMP$|^ADRM1$|^UCHL5$|^PSMD\d+$'),
    ('spliceosome/snRNP',     r'^SF3[AB]\d|^SNRP|^LSM\d|^PRPF\d|^EFTUD|^SMU1$|^SNU13$|^PLRG1$|'
                              r'^CRNKL1$|^AQR$|^ISY1|^XAB2$|^BUD31$|^RBM22$|^U2AF|^SRSF\d|^DDX(23|41|46)$|^CDC5L$'),
    ('translation initiation', r'^EIF\d|^EEF\d|^ETF1$|^NACA$|^BTF3$'),
    ('cullin-RING ligase',    r'^CUL\d|^RBX1$|^KCTD10$|^NEDD8$|^COP1$|^FBXW7$|^ARIH1$|^CAND1$|^ELO[BC]$|^DTL$|^DCAF\d'),
    ('TRiC/CCT chaperonin',   r'^CCT\d|^TCP1$'),
    ('RNA Pol II',            r'^POLR2[A-L]$|^GTF2|^SUPT\d|^TAF\d|^MED\d'),
    ('replication',           r'^MCM\d$|^ORC\d$|^CDC(6|7|45)$|^CDT1$|^GINS\d$|^POL[AED]\d?|^PCNA$|'
                              r'^RFC\d$|^RRM\d$|^DBF4$|^TICRR$|^MCM10$|^DONSON$|^PRIM\d$|^LRR1$|^MTBP$'),
    ('mitochondrial/OXPHOS',  r'^NDUF|^SDH[A-D]|^UQCR|^COX\d|^ATP5|^TIMM|^TOMM|^MRPL|^MRPS'),
    ('vesicle/COPI-COPII',    r'^COP[AB]\d?$|^ARCN1$|^SEC\d|^SAR1|^ARF\d|^TRAPPC|^VPS\d|^AP\d[MSB]\d'),
    ('actin/Arp2/3',          r'^ACT[RBG]\d?$|^ARPC\d|^CFL\d$|^CAPZ|^WDR1$|^PFN1$|^TLN\d$|^ITG[AB]\d|'
                              r'^RAC\d$|^PAK\d$|^DNM\d$|^ILK$|^RHOA$|^PPP1R12A$|^MYH9$'),
    ('nuclear pore',          r'^NUP\d|^NUPL|^RAN$|^RANBP\d|^KPN[AB]\d|^XPO\d|^CSE1L$|^TNPO\d'),
    ('V-ATPase',              r'^ATP6V\d'),
    ('tRNA synthetase',       r'^[A-Z]ARS[12]?$'),
    ('Integrator/CPSF',       r'^INTS\d|^CPSF\d|^NUDT21$|^CSTF\d|^SYMPK$'),
    ('chromatin/HAT-HDAC',    r'^KAT\d|^HDAC\d|^SMARC|^INO80|^RUVBL\d|^EP\d00$|^BRD\d$|^PBRM1$|^ACTL6A$'),
]
ORDER = [p[0] for p in PATTERNS]


def assign(genes, corum_path='/mnt/QPROF/groundtruth/corum_complexes_filtered.tsv'):
    lab = {}
    for g in genes:
        for name, pat in PATTERNS:
            if re.match(pat, g):
                lab[g] = name
                break
        else:
            lab[g] = 'other'
    return lab


def counts(lab):
    return collections.Counter(lab.values())
