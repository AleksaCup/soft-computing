# %% [markdown]
# # Soft Computing
# 
# ## Vežba 5 - OCR (Optical Character Recognition)

# %% [markdown]
# Cilj ovih vežbi je implementacija sistema za optičko prepoznavanje karaktera (OCR).<br>
# Za rad sa neuronskim mrežama koristićemo <a href="https://keras.io/">Keras</a> biblioteku. 

# %% [markdown]
# ### Tok aktivnosti implementacije OCR-a

# %% [markdown]
# Tok aktivnosti predstavlja korake koje je potrebno izvršiti prilikom implementacije OCR-a. 

# %% [markdown]
# <img src="images/tok_aktivnosti.png"/>
# 
# **Napomena:** Korake [5, 9] je moguće implementirati i korišćenjem HOG-a i klasifikatora po izboru.

# %% [markdown]
# ### Početak implementacije
# 
# Skup paketa/biblioteka sa prethodnih vežbi smo proširili Keras bibliotekom za rad sa neuronskim mrežama.

# %%
import numpy as np
import cv2 # OpenCV
import matplotlib
import matplotlib.pyplot as plt
import collections
import math
from scipy import ndimage

# %%
# iscrtavanje slika u notebook-u
#%matplotlib inline
# prikaz vecih slika
matplotlib.rcParams['figure.figsize'] = 16,12

# %%
# keras
from tensorflow import keras
from keras.models import Sequential
from keras.layers import Dense, Activation, Input

from keras.optimizers import SGD

# %% [markdown]
# ### Koraci [1, 3]
# 
# Ovi koraci su detaljno objašnjeni na prethodnim vežbama.

# %%
def load_image(path):
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)

def image_gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

def image_bin(image_gs):
    height, width = image_gs.shape[0:2]
    image_binary = np.ndarray((height, width), dtype=np.uint8)
    ret, image_bin = cv2.threshold(image_gs, 127, 255, cv2.THRESH_BINARY)
    return image_bin

def invert(image):
    return 255-image

def display_image(image, color=False):
    if color:
        plt.imshow(image)
    else:
        plt.imshow(image, 'gray')

def dilate(image):
    kernel = np.ones((3, 3)) # strukturni element 3x3 blok
    return cv2.dilate(image, kernel, iterations=1)

def erode(image):
    kernel = np.ones((3, 3)) # strukturni element 3x3 blok
    return cv2.erode(image, kernel, iterations=1)

# %% [markdown]
# Prilikom implementacije koraka [4, 9] oslonićemo se na slike vezane za **Primer 1**:
# * treniranje: **images/brojevi.png**
# * testiranje: **images/test.png**

# %% [markdown]
# ### Korak 4 - Izdvajanje regiona od interesa
# 
# U ovom koraku potrebno je izdvojiti samo regione (konture) od interesa. Potrebno je označiti regione od interesa na slici i napraviti listu slika od regiona koja će kasnije biti ulaz za neuronsku mrežu.
# 
# Kako bi svi regioni koje ćemo koristiti za neuronsku mrežu biti iste veličine, implementiraćemo metodu za promenu veličine slike na 28 x 28.

# %%
def resize_region(region):
    return cv2.resize(region, (28, 28), interpolation=cv2.INTER_NEAREST)

# %%
# test za proveru rada 
test_resize_img = load_image('images/test_resize.png')
test_resize_ref = (28, 28)
test_resize_res = resize_region(test_resize_img).shape[0:2]
print("Test resize passsed: ", test_resize_res == test_resize_ref)

# %% [markdown]
# Metoda za označavanje regiona od interesa treba da označi regione od interesa na originalnoj slici i za svaki region napravi posebnu sliku dimenzija 28 x 28. Kao povratnu vrednost vraća originalnu sliku na kojoj su obeleženi regioni i niz slika koje predstavljaju regione sortirane po rastućoj vrednosti **X** ose.
# 
# Za potrebe označavanja regiona iskoristićemo [**boundingRect**](https://docs.opencv.org/4.12.0/dd/d49/tutorial_py_contour_features.html), a za obeležavanje regiona [**rectangle**](https://docs.opencv.org/4.12.0/dc/da5/tutorial_py_drawing_functions.html) metodu OpenCV-ja.

# %%
def select_roi(image_orig, image_bin):
    contours, hierarchy = cv2.findContours(image_bin.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    sorted_regions = [] # lista sortiranih regiona po X osi
    regions_array = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour) # koordinate i velicina granicnog pravougaonika
        area = cv2.contourArea(contour)
        if area > 100 and h < 100 and h > 15 and w > 20:
            # kopirati [y:y+h+1, x:x+w+1] sa binarne slike i smestiti u novu sliku
            # oznaciti region pravougaonikom na originalnoj slici sa rectangle funkcijom
            region = image_bin[y:y+h+1, x:x+w+1]
            regions_array.append([resize_region(region), (x, y, w, h)])
            cv2.rectangle(image_orig, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    regions_array = sorted(regions_array, key=lambda x: x[1][0])
    sorted_regions = [region[0] for region in regions_array]
    return image_orig, sorted_regions

# %% [markdown]
# ### Korak 5 - Priprema podataka za obučavanje
# 
# Regioni od interesa su predstavljeni vektorom čiji su elementi matrice dimenzija 28 x 28. Elementi matrica su vrednosti 0 ili 255. Potrebno je skalirati vrednosti elemenata matrice na opseg [0, 1], kako bi se pogodio linearni deo sigmoid funkcije i smanjilo vreme obučavanja. Nakon skaliranja, matrice je potrebno transformisati u vektor od 784 elementa.

# %%
def scale_to_range(image):
    return image/255

# %%
# test za proveru
test_scale_matrix = np.array([[0, 255], [51, 153]], dtype='float')
test_scale_ref = np.array([[0., 1.], [0.2, 0.6]], dtype='float')
test_scale_res = scale_to_range(test_scale_matrix)
print("Test scale passed: ", np.array_equal(test_scale_res, test_scale_ref))

# %%
def matrix_to_vector(image):
    return image.flatten()

# %%
test_mtv = np.ndarray((28, 28))
test_mtv_ref = (784, )
test_mtv_res = matrix_to_vector(test_mtv).shape
print("Test matrix to vector passed: ", test_mtv_res == test_mtv_ref)

# %%
def prepare_for_ann(regions):
    ready_for_ann = []
    for region in regions:
        scale = scale_to_range(region)
        ready_for_ann.append(matrix_to_vector(scale))
    return ready_for_ann

# %% [markdown]
# Potrebno je konvertovati alfabet u niz pogodan za obučavanje neuronske mreže, odnosno niz čiji su svi elementi 0 osim elemenata čiji je indeks jednak indeksu elementa iz alfabeta za koji formiramo niz. 
# 
# Primeri:
# <ul>
#     <li>Prvi element alfabeta: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],</li>
#     <li>Drugi element alfabeta: [0, 1, 0, 0, 0, 0, 0, 0, 0, 0] itd.</li>
# </ul>

# %%
def convert_output(alphabet):
    nn_outputs = []
    for index in range(len(alphabet)):
        output = np.zeros(len(alphabet))
        output[index] = 1
        nn_outputs.append(output)
    return np.array(nn_outputs)

# %%
# test konverzije
test_convert_alphabet = [0, 1, 2]
test_convert_ref = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype='float')
test_convert_res = convert_output(test_convert_alphabet).astype('float')
print("Test convert output: ", np.array_equal(test_convert_res, test_convert_ref))

# %% [markdown]
# ### Koraci [6, 7]
# 
# Veštačka neuronska mreža se sastoji od 784 ulazna neurona, 128 neurona u skrivenom sloju i 10 neurona na izlazu. 
# 
# Zašto baš 784 neurona na ulazu i 10 neurona na izlazu?
# 
# Regione smo transformisali prvo na matricu dimenzija 28 x 28, a zatim u vektor od 784 elementa. Broj neurona na izlazu je posledica broja znakova u alfabetu. 
# 
# <img src="images/neuronska_mreza.png" />

# %%
def create_ann(output_size):
    ann = Sequential()
    ann.add(Input(shape=(784, )))
    ann.add(Dense(128, activation='sigmoid'))
    ann.add(Dense(output_size, activation='sigmoid'))

    # prikaz arhitekture i broja parametara
    ann.summary()
    return ann

# %%
def train_ann(ann, X_train, y_train, epochs):
    X_train = np.array(X_train, np.float32) # dati ulaz
    y_train = np.array(y_train, np.float32) # zeljeni izlazi na date ulaze
    
    print("\nTraining started...")
    sgd = SGD(learning_rate=0.01, momentum=0.9)
    ann.compile(loss='mean_squared_error', optimizer=sgd)
    ann.fit(X_train, y_train, epochs=epochs, batch_size=1, verbose=0, shuffle=False)
    print("\nTraining completed...")
    return ann

# %% [markdown]
# ### Korak 8 - Određivanje pobedničkog neurona
# 
# Pobednički neuron je neuron čija je aktivaciona vrednost najveća.

# %%
def winner(output):
    return max(enumerate(output), key=lambda x: x[1])[0]

# %%
# test winner
test_winner_output = [0., 0.2, 0.3, 0.95]
test_winner_ref = 3
test_winner_res = winner(test_winner_output)
print("Test winner passed: ", test_winner_res == test_winner_ref)

# %% [markdown]
# ### Korak 9 - Prikaz rezultata
# 
# Prikaz rezultata prepoznavanja - za svaki rezultat je potrebno pronaći indeks pobedničkog neurona koji ujedno predstavlja i indeks prepoznatog elementa u alfabetu. Karakter se dodaje u rezultujuću listu.

# %%
def display_result(outputs, alphabet):
    result = []
    for output in outputs:
        result.append(alphabet[winner(output)])
    return result

# %% [markdown]
# ### Primer 1
# 
# Implementirati sistem koji će vršiti optičko prepoznavanje brojeva. Sistem obučiti na **images/brojevi.png**, a testirati na **images/test.png**.

# %% [markdown]
# Za početak, učitavamo sliku za obučavanje veštačke neuronske mreže i transformišemo je u binarni oblik. Nakon toga označavamo regione od interesa i prikazujemo ih na originalnoj slici.

# %%
image_color = load_image('images/brojevi.png')
img = image_bin(image_gray(image_color))
img_bin = erode(dilate(img))
selected_regions, numbers = select_roi(image_color.copy(), img_bin)
display_image(selected_regions)

# %% [markdown]
# Zatim definišemo alfabet i vršimo treniranje veštačke neuronske mreže.

# %%
alphabet = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

inputs = prepare_for_ann(numbers)
outputs = convert_output(alphabet)
ann = create_ann(output_size=10)
ann = train_ann(ann, inputs, outputs, epochs=2000)

# %% [markdown]
# Verifikujemo obučenost neuronske mreže uz pomoć trećeg i četvrtog ulaznog vektora (brojevi 2 i 3). 

# %%
result = ann.predict(np.array(inputs[2:4], np.float32))
print(result)
print("\n")
print(display_result(result, alphabet))

# %% [markdown]
# Nakon verifikacije obučenosti neuronske mreže, prelazimo na testiranje.
# 
# Potrebno je da:
# * učitamo sliku za testiranje
# * transformišemo je u oblik pogodan za ulaz u neuronsku mrežu (na isti način kao što smo to uradili kod treniranja)
# * prikažemo rezultate predikcije

# %%
test_color = load_image('images/test.png')
test = image_bin(image_gray(test_color))
test_bin = erode(dilate(test))
selected_test, test_numbers = select_roi(test_color.copy(), test_bin)
display_image(selected_test)

# %%
test_inputs =  prepare_for_ann(test_numbers)
result = ann.predict(np.array(test_inputs, np.float32))
print(display_result(result, alphabet))

# %% [markdown]
# ### Primer 2
# 
# Implementirati sistem koji će vršiti optičko prepoznavanje slova. Sistem obučiti na **images/alphabet.png**, a testirati na **images/lorem_ipsum.png**.

# %% [markdown]
# ### K - Means

# %% [markdown]
# Kada je reč o čitanju stvarnog teksta, deo problema predstavlja i određivanje granica između reči i redova u tekstu. Kao rešenje moguće je koristiti K-Means algoritam i klasterizovati razmak između regiona u dva klastera:  
# * Razmak između slova u reči i  
# * Razmak između reči.
# 
# Koristićemo <a href="https://scikit-learn.org/1.7/modules/generated/sklearn.cluster.KMeans.html">scikit-learn</a> implementaciju K-Means algoritma.

# %%
from sklearn.cluster import KMeans

# %% [markdown]
# Potrebno je prvo modifikovati metodu za određivanje regiona od interesa tako da vraća i vrednosti rastojanja po X osi, između svih regiona.

# %%
def select_roi_with_distances(image_orig, image_bin):
    contours, hierarchy = cv2.findContours(image_bin.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions_array = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        region = image_bin[y:y+h+1, x:x+w+1]
        regions_array.append([resize_region(region), (x, y, w, h)])
        cv2.rectangle(image_orig, (x, y), (x+w, y+h), (0, 255, 0), 2)
    
    regions_array = sorted(regions_array, key=lambda x: x[1][0])
    
    sorted_regions = [region[0] for region in regions_array]
    sorted_rectangles = [region[1] for region in regions_array]
    region_distances = []
    # izdvojiti sortirane parametre opisujucih pravougaonika
    # izracunati rastojanja izmedju svih susednih regiona po X osi i dodati ih u niz rastojanja
    for index in range(0, len(sorted_rectangles) - 1):
        current = sorted_rectangles[index]
        next_rect = sorted_rectangles[index + 1]
        distance = next_rect[0] - (current[0] + current[2]) # x_next - (x_current + w_current)
        region_distances.append(distance)
    
    return image_orig, sorted_regions, region_distances

# %% [markdown]
# Zatim se vrši modifikacija metode za prikaz rezultata, tako da formira string sa razmacima između reči. Metodi je neophodno proslediti obučen KMeans objekat kako bi odredila koja grupa rastojanja predstavlja razmak između reči, a koja između slova, i na osnovu toga formirala string od elemenata pronađenih sa slike. 

# %%
def display_result_with_spaces(outputs, alphabet, k_means):
    # odredjivanje indeksa grupe koja odgovara rastojanju izmedju reci
    w_space_group = max(enumerate(k_means.cluster_centers_), key=lambda x: x[1])[0]
    result = alphabet[winner(outputs[0])]
    # iterativno dodavanje prepoznatih elemenata
    # dodavanje space karaktera ako je rastojanje izmedju dva slova odgovara rastojanju izmedju reci
    for idx, output in enumerate(outputs[1:, :]):
        if k_means.labels_[idx] == w_space_group:
            result += ' '
        result += alphabet[winner(output)]
    return result

# %% [markdown]
# Nakon što smo modifikovali pomoćne metode, prelazimo na obučavanje veštačke neuronske mreže. 
# 
# Prvo učitavamo sliku za obučavanje i prikazujemo naše regione od interesa.

# %%
image_color = load_image('images/alphabet.png')
img = image_bin(image_gray(image_color))
selected_regions, letters, region_distances = select_roi_with_distances(image_color.copy(), img)
print("Broj prepoznatih regiona: ", len(letters))
display_image(selected_regions)

# %% [markdown]
# Zatim definišemo alfabet i vršimo treniranje veštačke neuronske mreže

# %%
alphabet = ['A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z']
inputs = prepare_for_ann(letters)
outputs = convert_output(alphabet)
ann = create_ann(output_size=26)
ann = train_ann(ann, inputs, outputs, epochs=2000)

# %% [markdown]
# Vršimo testiranje obučene veštačke neuronske mreže tako što ćemo:
# * učitati sliku za testiranje
# * odrediti regione od interesa i rastojanja među njima
# * iskoristiti K-Means za grupisanje rastojanja u dve grupe (rastojanja između reči i rastojanja između slova)
# * prikazati rezultate predikcije.

# %%
image_color = load_image('images/lorem_ipsum.png')
img = image_bin(image_gray(image_color))
selected_regions, letters, distances = select_roi_with_distances(image_color.copy(), img)
print("Broj prepoznatih regiona: ", len(letters))
display_image(selected_regions)

# neophodno je da u K-Means algoritam bude prosledjena matrica u kojoj vrste odredjuju elemente
distances = np.array(distances).reshape(len(distances), 1)

k_means = KMeans(n_clusters=2)
k_means.fit(distances)

# %%
inputs = prepare_for_ann(letters)
results = ann.predict(np.array(inputs, np.float32))
print(display_result_with_spaces(results, alphabet, k_means))

# %% [markdown]
# ## Kompleksniji OCR
# 
# OCR sistemi vrše optičko prepoznavanje tekstualnih sadržaja sa fotografija, gde je fotografija ulazni parametar sistema.  
# 
# Performanse sistema će u mnogome zavisiti od pretpostavke o ulaznoj fotografiji:  
# * ako se takva fotografija pravi u realnom okruženju, normalno je za očekivati dosta spoljnih uticaja  
# * ukoliko pretpostavimo da ulazna fotografija neće biti pod uticajem određenog broja faktora iz okruženja sistem može da se pojednostavi (npr.: kamere u industrijskim pogonima prave fotografije u okruženju u kome se nivo osvetljenja može kontrolisati, uređaj za fotografisanje je uvek isti i pravi fotografije koje su "sličnog" oblika).
# 
# Do sada smo OCR sistem implementirali uz pretpostavku da je fotografija idealna i da je tekstualni sadržaj na njoj prost. Međutim, to najčešće nije slučaj. Ulazna fotografija će obično izgledati ovako:
# 
# <img src="images/cifre.jpg"/>

# %% [markdown]
# ### Obrada digitalne slike
# 
# Obrada digitalne slike predstavlja prvi skup aktivnosti OCR sistemu. Cilj ovog skupa aktivnosti jeste prilagođavanje ulazne fotografije da bi se nad njom mogla vršiti analiza sadržaja. Obrada digitalne slike može biti dosta složen proces, pošto bi on trebao biti u stanju da obradi bilo kakvu ulaznu fotografiju. Proces analize digitalne slike će biti mnogo jednostavniji ukoliko se fotografija prethodno dobro obradi i ukloni većina šuma.

# %% [markdown]
# #### Neuniformna osvetljenost fotografije
# 
# Cilj segmentacije jeste klasifikovanje piksela fotografije u one koji pripadaju sadržaju i one koji pripadaju pozadini. Do sada smo za segmentaciju koristili metode bazirane na računanju praga - **threshold**.  
# 
# Ukoliko se za celu fotografiju pronađe jedan prag segmentacije, problem se javlja ako su delovi fotografije osetno manje ili više osvetljeni od ostatka fotografije. Problem neuniformne osvetljenosti fotografije se može rešiti uz korišćenje **adaptivnog threshold-a**.

# %%
image_color = load_image('images/cifre2.jpg')
img = image_bin(image_gray(image_color))
display_image(img)

# %% [markdown]
# #### Šum na fotografiji nakon segmentacije
# 
# Proces segmentacije će pokušati da klasifikuje piksele tako da ih obeleži da pripadaju sadržaju ili pozadini, ali ne mora da znači da će u tome biti 100% uspešan.  
# 
# Na fotografiji koja je rezultat procesa segmentacije može postojati šum koji može znatno otežati analizu ovakve fotografije u narednim koracima OCR-a. Zbog toga je takav šum potrebno ukloniti u što većoj meri u ranim fazama korišćenjem **morfoloških operacija**.

# %% [markdown]
# ### Analiza digitalne slike
# 
# Analiza digitalne slike počinje kreiranjem skupa regiona(kontura) sa binarne slike. Takav skup regiona je potrebno analizirati i izvršiti njihovo prepoznavanje. Problem predstavlja činjenica da region ne mora izgledati uvek isto, iako predstavlja isti karakter. Jedan primer takve situacije jeste rotacija.

# %% [markdown]
# #### Zarotirani simboli na fotografiji
# 
# Svaki region se skalira na dimenzije 28 x 28 i formira matricu, a nakon toga se pretvara u vektor od 784 elementa. Očigledno je da će takva matrica izgledati drugačije ukoliko je region zarotiran, što će rezultovati činjenicom da ćemo na ulaz neuronske mreže dovesti ulazni vektor koji će jako loše opisivati region koji bi on trebalo da predstavlja. Posledica će biti loša predikcija od strane veštačke neuronske mreže. Zbog toga je regione potrebno zarotirati tako da se oni postave u prirodan položaj.

# %% [markdown]
# Tačke regiona je potrebno rotirati oko tačke **(c<sub>x</sub>, c<sub>y</sub>)** za zadati ugao **$\alpha = \pi / 2 - |\theta|$** gde su **c<sub>x</sub>, c<sub>y</sub> i $\theta$** parametri dobijeni iz osobina regiona. Na ovaj način treba da se dobiju slike regiona koje su "relativno" vertikalne. 

# %% [markdown]
# Formula za rotiranje tačke sa koordinatama **(x,y)** za ugao **$\alpha$** oko tačke sa koordinatama **(c<sub>x</sub>, c<sub>y</sub>)**:
# <img src="images/rotacija.jpg"/>

# %% [markdown]
# Za ovaj problem od pomoći nam mogu biti i:
# * [Geometrijske transformacije slika](https://docs.opencv.org/4.12.0/da/d6e/tutorial_py_geometric_transformations.html)  
# * [*Affine* transformacije](https://docs.opencv.org/4.12.0/d4/d61/tutorial_warp_affine.html).

# %%
image = load_image('images/pineapple.jpg')

# Ugao za koji okrecemo sliku
angle = 45 

# Centar oko kojeg zelimo rotirati sliku (u ovom slucaju, centar slike)
height, width = image.shape[:2]
center = (width / 2, height / 2)

rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
rotated_image = cv2.warpAffine(image, rotation_matrix, (width, height))

display_image(rotated_image)

# %% [markdown]
# #### Određivanje ugla zarotiranje slike
# 
# Sada želimo da izvršimo "inverznu" operaciju u odnosu na prethodni primer - želimo da "odrotiramo" sliku, tako što ćemo odrediti ugao za koji je zarotirana pomoću <i>Canny</i>-ja (koji će nam detektovati ivice) i <i>Hough</i>-a (koji će nam detektovati linije na slici sa ivicama). Nakon što smo detektovali linije, računamo ugao (u stepenima) za svaku detektovanu liniju - posmatramo početne i krajnje tačke te linije i na osnovu njih računamo ugao. Na kraju, računamo medijanu svih uglova i vršimo rotiranje slike.

# %%
img = load_image('images/angle.jpg')
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
img_edges = cv2.Canny(img_gray, 100, 100, apertureSize=3)
lines = cv2.HoughLinesP(img_edges, 1, math.pi / 180.0, 100, maxLineGap=5)

angles = []

for [[x1, y1, x2, y2]] in lines:
    angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
    angles.append(angle)

median_angle = np.median(angles)
img_rotated = ndimage.rotate(img, median_angle)
display_image(img_rotated)
print(median_angle)

# %% [markdown]
# #### Simboli koji se sastoje iz više regiona
# 
# Činjenica da se jedan simbol ne mora sastojati iz samo jednog regiona nama može predstavljati problem (npr: i, ž, ć...). Zbog toga je potrebno izvršiti spajanje kukica i kvačica u okolini simbola pre slanja podataka na predikciju neuronskoj mreži.
# 
# <img src="images/slovo.jpg"/>

# %% [markdown]
# Nakon spajanja kukica i kvačica na red dolazi skaliranje regiona na dimenzije 28 x 28. Region je sada niz tačaka čije su koordinate apsolutne koordinate na fotografiji sa koje su regioni preuzeti. Kako bi se isekao pravougaonik oko regiona potrebno je proći kroz sve tačke regiona i koordinate svake od njih prebaciti iz apsolutnih u relativne koordinate u odnosu na poziciju tačke unutar regiona.

# %% [markdown]
# ## Zadaci

# %% [markdown]
# ### Zadatak 1 - Kalkulator
# 
# Implementirati OCR za kalkulator. Obučiti sistem na **images/kalkulator_alfabet.png**. Testirati na:
# * **images/sabiranje.png**
# * **images/oduzimanje.png**
# * **images/slozen_izraz.png**

# %% [markdown]
# ### Zadatak 2 - Redovi
# 
# Implementirati OCR koji će moći čitati tekst sa više redova. Obučiti sistem na **images/alphabet.png**. Testirati na: **images/redovi.png**.

# %% [markdown]
# ### Zadatak 3 - Kukice
# 
# Implementirati OCR koji će moći čitati simbole koji se sastoje iz više regiona. Obučiti sistem na **images/obucavanje.jpg**. Testirati na **images/testiranje.jpg**.

# %% [markdown]
# ### Zadatak 4 - Zarotirani simboli
# 
# Implementirati OCR koji će moći čitati zarotirane simbole. Obučiti sistem na **images/alfabet_zarotirani.png**. Testirati na **images/test_zarotirani.png**.

# %%



