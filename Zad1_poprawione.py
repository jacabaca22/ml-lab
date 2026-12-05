import numpy as np

import numpy as np

tab = np.arange(5,81,5)
tab = tab.reshape(4,-1)
print(tab)
print("Wiersz indeks 2 , kolumna indeks 1 ",tab[2,1])
print("Ostatni wiersz przedostatnia kolumna:", tab[-1,-2])
print("Wiersze od 0 do 2 ",tab[0:3,:])
print("Ostatnie dwie kolumny tablicy",tab[:,-2:])
print("Przeciecie wierszy o indeksach 0,1 i kolumn o indeksach 2,3",tab[0:2,2:4])
print("Wiersze o indeksach patrzystych",tab[0::2,:])
print("Wiersze o kolumnach niepatrzystych",tab[:,1::2])
print("Jednoczesnie w nieparzystych wierszach i co trzeciej kolumnie: ",tab[1::2,0::3])

