## Most Influential Features on Sweetness Identified Through Regression and Classification Analyses

In the regression analysis performed with the XGBoost model to explain the variation 
in sweetness intensities, feature importance and SHAP analyses highlighted the most 
important molecular descriptors. The descriptors detailed below reflect the chemical 
and physical properties associated with sweetness intensity.

### ETA_dAlpha_B

The ETA_dAlpha_B descriptor measures the presence of hydrogen-bond acceptor atoms and/or the polar surface area within a molecule 
(Mordred, 2026; Seth et al., 2020).

---

### AETA_alpha (averaged ETA core count)

AETA_alpha is an extended topochemical atom (ETA) descriptor that gives the average of the core count values of the non-hydrogen 
atoms in a molecule. The core count $\alpha_i$ of an atom is calculated as follows:

$$
\alpha_i = \frac{Z_i - Z_i^{v}}{Z_i^{v}} \cdot \frac{1}{PN_i - 1}
$$

$$
AETA\_alpha = \frac{1}{N_v}\sum_{i=1}^{N_v} \alpha_i
$$

Where:  
* $Z_i$ is the atomic number of atom $i$,  
* $Z_i^{v}$ is the number of valence electrons of atom $i$,  
* $PN_i$ is the period number of atom $i$,  
* $N_v$ is the number of non-hydrogen atoms in the molecule.

The ETA parameter $\alpha$ is related to the size or bulk of the atoms (Roy & Das, 2011; Mordred, 2026).

---

### ETA_dEpsilon_D

ETA_dEpsilon_D is an extended topochemical index that quantifies the contribution of hydrogen‑bond‑donor atoms 
(De & Roy, 2018; Mordred, 2026).

---

### GATS2p (Geary coefficient of lag 2 weighted by polarizability)

GATS2p is a molecular descriptor representing the Geary coefficient at a topological distance (lag) of 2, weighted by polarizability. 
Geary's coefficient is an autocorrelation function originally used in ecological studies to measure the spatial distribution of 
environmental properties and is applied to molecular structures in a manner analogous to the Moreau–Broto function. 
The Moran and Geary functions provide true autocorrelation by taking into account mean and standard deviation values. 
The Geary coefficient $c_k$ is defined as follows:

$$
c_k = \frac{\displaystyle\frac{1}{2V_k}\sum_{i=1}^{A}\sum_{j=1}^{A}(w_i - w_j)^2\,\delta(d_{ij},k)}{\displaystyle\frac{1}{A-1}\sum_{i=1}^{A}(w_i - \bar{w})^2}
$$

Where:  
* $c_k$ is the Geary coefficient at lag $k$  
* $V_k$ is the number of atom pairs at lag $k$  
* $w_i$, $w_j$ represent any atomic property on the molecule  
* $\bar{w}$ is the mean value of that property across the molecule  
* $A$ is the number of atoms  
* $k$ is the specified lag value (topological distance)  
* $d_{ij}$ is the topological distance between the *i*-th and *j*-th atoms  
* $\delta(d_{ij}, k)$ is the Kronecker delta function (1 if $d_{ij} = k$, else 0)

The Geary coefficient is a distance-type function that ranges from zero to infinity. A strong autocorrelation yields low index values. 
Positive autocorrelation gives values between 0 and 1, while negative autocorrelation gives values greater than 1. When no correlation 
is present, the reference value is taken as $c_k = 1$ (Puzyn et al., 2010).

---

### piPC5 (5‑ordered π-path count – log scale)

piPC5 is a molecular descriptor that provides the logarithmic count of bond paths of length 5 in the molecule, where each path 
is weighted by the product of the bond orders along it (Mordred, 2026).

---

### GATS1pe (Geary coefficient of lag 1 weighted by Pauling EN)

GATS1pe is a molecular descriptor representing the Geary coefficient at a topological distance (lag) of 1, weighted by Pauling 
electronegativity. It is calculated with the Geary coefficient formula given for GATS2p (Mordred, 2026).

---

### ETA_dPsi_A

A descriptor that measures a molecule's propensity to form hydrogen bonds  
(Gooch et al., 2017; Mordred, 2026).

---

### AATS0p (averaged Moreau–Broto autocorrelation of lag 0 weighted by polarizability)

AATS0p gives the average of the squared polarizability values of all atoms in a molecule. For lag 0, instead of a 
topological distance between two atoms, each atom's own squared polarizability value is used and averaged (Mordred, 2026).

---

### AATSC0p (averaged and centered Moreau–Broto autocorrelation of lag 0 weighted by polarizability)
Autocorrelation molecular descriptors are used to measure the distribution of specific 
properties within a molecule according to topological distances (lags). These descriptors 
include the weighted product of properties between pairs of atoms separated by a given 
distance (lag k) and determine the distribution of properties among atoms within the 
molecule. The general Moreau–Broto autocorrelation formula is given below 
(Puzyn et al., 2010):

$$
ATS_k = \frac{1}{2} \sum_{i=1}^{A} \sum_{j=1}^{A} w_i \cdot w_j \cdot \delta(d_{ij}, k)
$$

Where:  
* $A$ is the total number of atoms in the molecule,
* $w_i$ and $w_j$ represent atomic properties (e.g., polarizability),
* $d_{ij}$ is the topological distance (number of bonds) between atoms,
* $\delta(d_{ij}, k)$ is the Kronecker delta function (1 if $d_{ij}=k$, otherwise 0).

This formula gives the autocorrelation of atom pairs in terms of a specific property 
based on their topological distance.

AATSC0p is a Moreau–Broto autocorrelation descriptor with lag 0, weighted by 
polarizability. Lag 0 includes the squared polarizability values of all atoms in the 
molecule, and the average of these values is taken. When $k = 0$, the Kronecker 
delta only includes each atom's own squared polarizability value.

$$
ATS_0 = \sum_{i=1}^{A} w_i^2
$$

This expression gives the sum of the squared polarizability values of all atoms and 
reflects the general distribution of polarizability within the molecule. To reduce 
correlation among descriptors and to make them more suitable for statistical analyses, 
centered (mean-subtracted) polarizability values are used.

The formula for the AATSC descriptor is as follows:

$$
AATSC_k = \frac{ATSC_k}{\Delta_k}
$$

Where:  
* $AATSC_k$ is the averaged autocorrelation at distance $k$,  
* $ATSC_k$ denotes the total autocorrelation value at distance $k$,  
* $\Delta_k$ denotes the number of node pairs at distance $k$.

This formula yields the average autocorrelation value by normalizing $ATSC_k$ with 
$\Delta_k$, allowing the distribution of atomic properties by topological distance 
within the molecule to be analysed in a mean-centred manner (Mordred, 2026).

---

### Mi (mean of constitutional weighted by ionization potential)

Mi is a constitutional descriptor that gives the mean of the first ionization potentials of the atoms in a molecule, each scaled 
by the ionization potential of the carbon atom:

$$
Mi = \frac{1}{A}\sum_{i=1}^{A}\frac{I_i}{I_C}
$$

Where:  
* $A$ is the total number of atoms in the molecule, including hydrogen atoms,  
* $I_i$ is the first ionization potential of atom $i$,  
* $I_C$ is the first ionization potential of the carbon atom

(Mordred, 2026).

---

In the classification analysis performed with the XGBoost model to distinguish between sweet and non-sweet compounds, feature importance analysis identified the most important molecular descriptors and fingerprint bits. The features listed below reflect the most important molecular features in discriminating between sweet and non-sweet compounds.

---

### MACCS_Bit_53 (MACCS key 53, QHAAAQH)

MACCS_Bit_53 is the MACCS structural key 53. The key is set to 1 when two heteroatoms (atoms other than carbon and hydrogen), 
each bearing at least one hydrogen atom, are connected by a path of four bonds through three other atoms. 
In RDKit, the key is defined by the SMARTS pattern `[!#6;!#1;!H0]~*~*~*~[!#6;!#1;!H0]` (Durant et al., 2002; Landrum, 2006).

---

### nHBDon (number of hydrogen bond donors)

nHBDon is a molecular descriptor that gives the number of hydrogen bond donors in a molecule. Mordred calculates it with the 
RDKit hydrogen bond donor count (Landrum, 2006; Mordred, 2026).

---

### ATSC1Z (centered Moreau–Broto autocorrelation of lag 1 weighted by atomic number)

ATSC1Z is the centered Moreau–Broto autocorrelation at a topological distance of one bond (lag 1), weighted by atomic number. 
Centered autocorrelations use the deviations of the atomic property values from their mean over the molecule (Mordred, 2026).

---

### AATSC1m (averaged and centered Moreau–Broto autocorrelation of lag 1 weighted by mass)

AATSC1m is a molecular descriptor that expresses the averaged, mean-centered Moreau–Broto autocorrelation coefficient calculated 
at a topological distance of one bond (lag 1), weighted by atomic mass (Mordred, 2026).

---

### AtomPair_Bit_1072 (atom pair fingerprint bit 1072)

AtomPair_Bit_1072 is bit 1072 of the 2048-bit hashed atom pair fingerprint calculated with RDKit. An atom pair describes two atoms 
by their element, number of non-hydrogen neighbours and number of π electrons, together with the topological distance between them. 
Because the fingerprint is hashed, more than one atom pair can set the same bit (Carhart et al., 1985; Landrum, 2006).

---

### SMR_VSA1 (MOE MR VSA Descriptor 1, −∞ < x < 1.29)

SMR_VSA1 is a MOE (Molecular Operating Environment) type descriptor based on Wildman–Crippen molar refractivity (MR) contributions 
and atomic van der Waals surface areas. It gives the summed surface areas of atoms whose MR contributions are below 1.29 
(Labute, 2000; Mordred, 2026).

---

### SlogP_VSA6 (MOE logP VSA Descriptor 6, 0.15 ≤ x < 0.20)

SlogP_VSA6 is a MOE (Molecular Operating Environment) type descriptor based on Wildman–Crippen logP contributions and atomic van der 
Waals surface areas. It gives the summed surface areas of atoms whose logP contributions fall within the range 0.15–0.20. LogP is a 
parameter describing a molecule's lipophilicity (Labute, 2000; Mordred, 2026).

---

### MATS4c (Moran coefficient of lag 4 weighted by Gasteiger charge)

MATS4c is a molecular descriptor expressing the Moran autocorrelation coefficient for atom pairs separated by four bonds (lag 4), weighted by Gasteiger charge. The Moran coefficient measures how atomic properties are distributed within a molecule and is given by the following equation
(Mordred, 2026; Puzyn et al., 2010):

$$
I_k = \frac{\displaystyle\frac{1}{V_k}\sum_{i=1}^{A}\sum_{j=1}^{A}(w_i - \bar{w})(w_j - \bar{w})\,\delta(d_{ij},k)}{\displaystyle\frac{1}{A}\sum_{i=1}^{A}(w_i - \bar{w})^{2}}
$$

Where:  
* $I_k$ is the Moran coefficient at lag $k$  
* $V_k$ is the number of atom pairs at lag $k$  
* $w_i$, $w_j$ are the atomic properties under consideration  
* $\bar{w}$ is the mean value of that property over all atoms  
* $d_{ij}$ is the topological distance between atoms $i$ and $j$  
* $\delta(d_{ij}, k)$ is the Kronecker delta (1 if $d_{ij}=k$, otherwise 0)  
* $A$ is the total number of atoms in the molecule

The Moran coefficient generally takes a value in the range $[-1, +1]$. In this equation, $w_i$ represents the Gasteiger charge of atom $i$, and $\bar{w}$ denotes the mean Gasteiger charge across all atoms in the molecule. Positive autocorrelation corresponds to positive values of the coefficient, 
whereas negative autocorrelation yields negative values (Puzyn et al., 2010).

---

### ATSC5dv (centered Moreau–Broto autocorrelation of lag 5 weighted by valence electrons)

ATSC5dv is the centered Moreau–Broto autocorrelation at a topological distance of five bonds (lag 5). The atomic weight that 
Mordred labels "valence electrons" is the valence vertex degree $\delta_i^{v}$:

$$
\delta_i^{v} = \frac{Z_i^{v} - h_i}{Z_i - Z_i^{v} - 1}
$$

Where:  
* $\delta_i^{v}$ is the valence vertex degree of atom $i$,  
* $Z_i^{v}$ is the number of valence electrons of atom $i$,  
* $h_i$ is the number of hydrogen atoms bonded to atom $i$,  
* $Z_i$ is the atomic number of atom $i$

(Mordred, 2026).

---

### EState_VSA9 (EState VSA Descriptor 9, 4.69 ≤ x < 9.17)

EState_VSA9 is a MOE (Molecular Operating Environment) type descriptor that gives the summed van der Waals surface areas of atoms 
whose electrotopological state (E-State) indices fall within the range 4.69–9.17 (Hall & Kier, 1995; Labute, 2000; Mordred, 2026).

---

## References

Carhart, R. E., Smith, D. H., & Venkataraghavan, R. (1985). Atom pairs as molecular features in structure-activity studies: Definition and applications. *Journal of Chemical Information and Computer Sciences*, *25*(2), 64–73. https://doi.org/10.1021/ci00046a002

De, P., & Roy, K. (2018). Greener chemicals for the future: QSAR modelling of the PBT index using ETA descriptors. *SAR and QSAR in Environmental Research*, *29*(4), 319–337. https://doi.org/10.1080/1062936X.2018.1436086

Durant, J. L., Leland, B. A., Henry, D. R., & Nourse, J. G. (2002). Reoptimization of MDL keys for use in drug discovery. *Journal of Chemical Information and Computer Sciences*, *42*(6), 1273–1280. https://doi.org/10.1021/ci010132r

Gooch, A., Sizochenko, N., Rasulev, B., Gorb, L., & Leszczynski, J. (2017). In vivo toxicity of nitroaromatics: A comprehensive quantitative structure–activity relationship study. *Environmental Toxicology and Chemistry*, *36*(8), 2227–2233. https://doi.org/10.1002/etc.3761

Hall, L. H., & Kier, L. B. (1995). Electrotopological state indices for atom types: A novel combination of electronic, topological, and valence state information. *Journal of Chemical Information and Computer Sciences*, *35*(6), 1039–1045. https://doi.org/10.1021/ci00028a014

Labute, P. (2000). A widely applicable set of descriptors. *Journal of Molecular Graphics and Modelling*, *18*(4–5), 464–477. https://doi.org/10.1016/S1093-3263(00)00068-1

Landrum, G. (2006). *RDKit: Open-source cheminformatics*. https://www.rdkit.org/

Mordred. (2026). *Descriptor list (Mordred molecular descriptor calculator)*. https://mordred-descriptor.github.io/documentation/master/descriptors.html

Puzyn, T., Leszczynski, J., & Cronin, M. T. D. (Eds.). (2010). *Recent Advances in QSAR Studies: Methods and Applications* (Challenges and Advances in Computational Chemistry and Physics, Vol. 8). Springer, Dordrecht. https://doi.org/10.1007/978-1-4020-9783-6

Roy, K., & Das, R. N. (2011). On some novel extended topochemical atom (ETA) parameters for effective encoding of chemical information and modelling of fundamental physicochemical properties. *SAR and QSAR in Environmental Research*, *22*(5–6), 451–472. https://doi.org/10.1080/1062936X.2011.569900

Seth, A., Ojha, P. K., & Roy, K. (2020). QSAR modeling with ETA indices for cytotoxicity and enzymatic activity of diverse chemicals. *Journal of Hazardous Materials*, *394*, 122498. https://doi.org/10.1016/j.jhazmat.2020.122498
