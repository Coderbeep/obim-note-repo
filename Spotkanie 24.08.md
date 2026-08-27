Ilość energii potencjalnie dostępnej konwekcyjnie, sprawdzać po pionowym rzucie atmosfery

Czy model jest w stanie zreprodukować ilość energii w profilu pionowym atmosfery. To jest chyba najbardziej SOTA informacja w community modelingowym.


Metpy, Thuner (PCSS), George Bryan z NCARu

[https://github.com/bczernecki/thundeR](thunder)


- Ilość poziomów wertykalnych - jakie ma znaczenie? Interpolacja brakujących informacji w pionie. Generalnie da się to zrobić.
- Dynamical downscaling - wykorzystywane operacyjne (sprawdzić, dobra odbitka na argumenty reviewerów)
- Czy nie warto rozwijać modele downscalingowe oparte o modele wiązkowe
- Uruchamianie z różnych szumów albo zmiana parametryzacji (większość ludzi wykorzystuje zaszumienie pola początkowego)
- ERA6 - game changer
- Chemistry model, puszczane w WCSS (Warszawa, Wrocław) - temat ucichł bo ciepłe zimy
- Indeks CAPE
- American Metrological Society (cutting edge, nwm dlaczego najlepsze dla nas). Konferencje AMS
- ICSS? ESSL
- Gradient based meteorology - szukamy warunków sprzyjających
- Gradient temperatury musi byc wiekszy niz 6 stopni na kilometr
- IMGW poddało się, system hydrologii (myląca nazwa) dane są dostępne za darmo, jest ponad 1000 stacji które na bieżąco wysyłają dane (agro meteo, edwin?, wbrew pozorom calkiem niezłe) - dach PCSS
- Pomyśleć o sposobie integracji z danymi obserwacyjnymi, bo jest ich w Polsce dużo.


---

# Summary
Jak liczyć energię w wąskiej domenie, czy coś takiego jest w ogóle robione dla modeli LAM?

- [ ] Download CERRA
- [ ] Get to know with Drs. repositories on Github