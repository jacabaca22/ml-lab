**random_state 42** to ziarno generatora liczb losowych - z tym samym ziarnem uzyskujemy te same wartości (w tym przypadku pacjentek, które wartości trafią gdzie zależy od random_state - liczba nie jest ważne tylko ważne by była stała)

**stratify=y** propocja klas w obu zbiorach - np jezeli w calych danych znajduje sie 35 procent osob co maja cukrzyce - to w zbiorze zarowno testowym jak i treningowym tez powinno byc ich tyle

**scaler.fit_transform a scaler.transform** na train liczy średnią i odchylenie standardowe ze wszystkich wartości treningowych i skaluje, a dla testowych tego nie robi bo wtedy model podejrzałby dane testowe - dlaczego to skalowanie jest tak ważne ? bo np wartości insulin (0-800) zdominowałyby wartości pregnancy(0-17)




