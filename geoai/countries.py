"""
Todos los países y territorios con cobertura en GeoGuessr.

Campos: iso2, nombre en inglés (para los prompts de CLIP), nombre en español,
lat/lon representativos (centro aproximado de la cobertura), lado de
conducción ("L" izquierda / "R" derecha / None), continente y cobertura
("oficial" o "limitada" = solo algunos tramos / trekker / no oficial).

Puedes desactivar los de cobertura limitada con GEOAI_INCLUDE_LIMITED=0.
"""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Country:
    iso2: str
    name: str
    nombre: str
    lat: float
    lon: float
    drive: str | None
    continent: str
    coverage: str = "oficial"


_RAW = [
    # ---------------- Europa ----------------
    ("AL", "Albania", "Albania", 41.33, 19.82, "R", "Europa"),
    ("AD", "Andorra", "Andorra", 42.51, 1.52, "R", "Europa"),
    ("AT", "Austria", "Austria", 47.52, 14.55, "R", "Europa"),
    ("AX", "Aland Islands", "Islas Åland", 60.20, 19.95, "R", "Europa"),
    ("BY", "Belarus", "Bielorrusia", 53.90, 27.57, "R", "Europa", "limitada"),
    ("BE", "Belgium", "Bélgica", 50.64, 4.67, "R", "Europa"),
    ("BA", "Bosnia and Herzegovina", "Bosnia y Herzegovina", 43.92, 17.68, "R", "Europa", "limitada"),
    ("BG", "Bulgaria", "Bulgaria", 42.73, 25.49, "R", "Europa"),
    ("HR", "Croatia", "Croacia", 45.10, 15.20, "R", "Europa"),
    ("CY", "Cyprus", "Chipre", 34.92, 33.10, "L", "Europa"),
    ("CZ", "Czechia", "Chequia", 49.82, 15.47, "R", "Europa"),
    ("DK", "Denmark", "Dinamarca", 55.90, 9.60, "R", "Europa"),
    ("EE", "Estonia", "Estonia", 58.60, 25.00, "R", "Europa"),
    ("FO", "Faroe Islands", "Islas Feroe", 62.00, -6.90, "R", "Europa"),
    ("FI", "Finland", "Finlandia", 62.00, 25.70, "R", "Europa"),
    ("FR", "France", "Francia", 46.60, 2.40, "R", "Europa"),
    ("GE", "Georgia", "Georgia", 42.00, 43.50, "R", "Europa"),
    ("DE", "Germany", "Alemania", 51.10, 10.40, "R", "Europa"),
    ("GI", "Gibraltar", "Gibraltar", 36.14, -5.35, "R", "Europa"),
    ("GR", "Greece", "Grecia", 39.07, 22.00, "R", "Europa"),
    ("HU", "Hungary", "Hungría", 47.16, 19.50, "R", "Europa"),
    ("IS", "Iceland", "Islandia", 64.96, -19.00, "R", "Europa"),
    ("IE", "Ireland", "Irlanda", 53.30, -8.00, "L", "Europa"),
    ("IM", "Isle of Man", "Isla de Man", 54.23, -4.55, "L", "Europa"),
    ("IT", "Italy", "Italia", 42.50, 12.60, "R", "Europa"),
    ("JE", "Jersey", "Jersey", 49.21, -2.13, "L", "Europa"),
    ("LV", "Latvia", "Letonia", 56.88, 24.60, "R", "Europa"),
    ("LI", "Liechtenstein", "Liechtenstein", 47.14, 9.55, "R", "Europa"),
    ("LT", "Lithuania", "Lituania", 55.17, 23.88, "R", "Europa"),
    ("LU", "Luxembourg", "Luxemburgo", 49.82, 6.13, "R", "Europa"),
    ("MT", "Malta", "Malta", 35.92, 14.40, "L", "Europa"),
    ("MC", "Monaco", "Mónaco", 43.74, 7.42, "R", "Europa"),
    ("ME", "Montenegro", "Montenegro", 42.70, 19.37, "R", "Europa"),
    ("NL", "Netherlands", "Países Bajos", 52.13, 5.29, "R", "Europa"),
    ("MK", "North Macedonia", "Macedonia del Norte", 41.60, 21.70, "R", "Europa"),
    ("NO", "Norway", "Noruega", 61.50, 9.00, "R", "Europa"),
    ("PL", "Poland", "Polonia", 51.90, 19.10, "R", "Europa"),
    ("PT", "Portugal", "Portugal", 39.60, -8.00, "R", "Europa"),
    ("RO", "Romania", "Rumania", 45.90, 24.97, "R", "Europa"),
    ("RU", "Russia", "Rusia", 56.30, 44.00, "R", "Europa"),
    ("SM", "San Marino", "San Marino", 43.94, 12.46, "R", "Europa"),
    ("RS", "Serbia", "Serbia", 44.00, 20.90, "R", "Europa"),
    ("SK", "Slovakia", "Eslovaquia", 48.67, 19.70, "R", "Europa"),
    ("SI", "Slovenia", "Eslovenia", 46.15, 14.99, "R", "Europa"),
    ("ES", "Spain", "España", 40.20, -3.70, "R", "Europa"),
    ("SJ", "Svalbard", "Svalbard", 78.22, 15.65, "R", "Europa"),
    ("SE", "Sweden", "Suecia", 60.50, 15.50, "R", "Europa"),
    ("CH", "Switzerland", "Suiza", 46.80, 8.20, "R", "Europa"),
    ("TR", "Turkey", "Turquía", 39.00, 35.20, "R", "Europa"),
    ("UA", "Ukraine", "Ucrania", 49.00, 31.30, "R", "Europa"),
    ("GB", "United Kingdom", "Reino Unido", 52.80, -1.60, "L", "Europa"),
    ("VA", "Vatican City", "Ciudad del Vaticano", 41.90, 12.45, "R", "Europa", "limitada"),
    # ---------------- Asia ----------------
    ("BD", "Bangladesh", "Bangladés", 23.70, 90.40, "L", "Asia"),
    ("BT", "Bhutan", "Bután", 27.47, 89.64, "L", "Asia"),
    ("KH", "Cambodia", "Camboya", 12.57, 104.99, "R", "Asia"),
    ("CN", "China", "China", 39.90, 116.40, "R", "Asia", "limitada"),
    ("CX", "Christmas Island", "Isla de Navidad", -10.49, 105.62, "L", "Asia"),
    ("HK", "Hong Kong", "Hong Kong", 22.32, 114.17, "L", "Asia"),
    ("IN", "India", "India", 21.00, 78.00, "L", "Asia"),
    ("ID", "Indonesia", "Indonesia", -7.25, 110.40, "L", "Asia"),
    ("IQ", "Iraq", "Irak (Kurdistán)", 36.19, 44.01, "R", "Asia", "limitada"),
    ("IL", "Israel", "Israel", 31.50, 34.85, "R", "Asia"),
    ("JP", "Japan", "Japón", 36.20, 138.25, "L", "Asia"),
    ("JO", "Jordan", "Jordania", 31.95, 35.93, "R", "Asia"),
    ("KZ", "Kazakhstan", "Kazajistán", 48.00, 68.00, "R", "Asia"),
    ("KG", "Kyrgyzstan", "Kirguistán", 41.20, 74.77, "R", "Asia"),
    ("LA", "Laos", "Laos", 19.86, 102.50, "R", "Asia"),
    ("LB", "Lebanon", "Líbano", 33.85, 35.86, "R", "Asia"),
    ("MO", "Macau", "Macao", 22.20, 113.55, "L", "Asia"),
    ("MY", "Malaysia", "Malasia", 4.20, 101.98, "L", "Asia"),
    ("MN", "Mongolia", "Mongolia", 46.86, 103.85, "R", "Asia"),
    ("NP", "Nepal", "Nepal", 28.39, 84.12, "L", "Asia"),
    ("OM", "Oman", "Omán", 22.50, 57.50, "R", "Asia"),
    ("PK", "Pakistan", "Pakistán", 33.70, 73.05, "L", "Asia", "limitada"),
    ("PS", "Palestine", "Palestina", 31.95, 35.23, "R", "Asia", "limitada"),
    ("PH", "Philippines", "Filipinas", 12.88, 121.77, "R", "Asia"),
    ("QA", "Qatar", "Catar", 25.29, 51.53, "R", "Asia"),
    ("SG", "Singapore", "Singapur", 1.35, 103.82, "L", "Asia"),
    ("KR", "South Korea", "Corea del Sur", 36.50, 127.80, "R", "Asia"),
    ("LK", "Sri Lanka", "Sri Lanka", 7.87, 80.77, "L", "Asia"),
    ("TW", "Taiwan", "Taiwán", 23.70, 120.96, "R", "Asia"),
    ("TH", "Thailand", "Tailandia", 15.87, 100.99, "L", "Asia"),
    ("AE", "United Arab Emirates", "Emiratos Árabes Unidos", 24.40, 54.60, "R", "Asia"),
    ("VN", "Vietnam", "Vietnam", 16.05, 108.20, "R", "Asia"),
    # ---------------- África ----------------
    ("BW", "Botswana", "Botsuana", -22.33, 24.68, "L", "África"),
    ("EG", "Egypt", "Egipto", 30.04, 31.24, "R", "África", "limitada"),
    ("SZ", "Eswatini", "Esuatini", -26.52, 31.47, "L", "África"),
    ("GH", "Ghana", "Ghana", 7.95, -1.02, "R", "África"),
    ("KE", "Kenya", "Kenia", -0.02, 37.90, "L", "África"),
    ("LS", "Lesotho", "Lesoto", -29.60, 28.23, "L", "África"),
    ("MG", "Madagascar", "Madagascar", -18.88, 47.51, "R", "África", "limitada"),
    ("ML", "Mali", "Malí", 12.64, -8.00, "R", "África", "limitada"),
    ("NA", "Namibia", "Namibia", -22.56, 17.08, "L", "África"),
    ("NG", "Nigeria", "Nigeria", 9.08, 8.68, "R", "África"),
    ("RE", "Reunion", "Reunión", -21.12, 55.54, "R", "África"),
    ("RW", "Rwanda", "Ruanda", -1.94, 29.87, "R", "África"),
    ("ST", "Sao Tome and Principe", "Santo Tomé y Príncipe", 0.33, 6.73, "R", "África"),
    ("SN", "Senegal", "Senegal", 14.50, -14.45, "R", "África"),
    ("ZA", "South Africa", "Sudáfrica", -28.50, 24.70, "L", "África"),
    ("TZ", "Tanzania", "Tanzania", -6.37, 34.89, "L", "África"),
    ("TN", "Tunisia", "Túnez", 35.00, 10.00, "R", "África"),
    ("UG", "Uganda", "Uganda", 1.37, 32.29, "L", "África"),
    # ---------------- América ----------------
    ("AR", "Argentina", "Argentina", -34.00, -64.00, "R", "América"),
    ("BM", "Bermuda", "Bermudas", 32.31, -64.75, "L", "América"),
    ("BO", "Bolivia", "Bolivia", -17.00, -65.00, "R", "América"),
    ("BR", "Brazil", "Brasil", -14.24, -51.93, "R", "América"),
    ("CA", "Canada", "Canadá", 49.90, -97.10, "R", "América"),
    ("CL", "Chile", "Chile", -35.00, -71.30, "R", "América"),
    ("CO", "Colombia", "Colombia", 4.57, -74.30, "R", "América"),
    ("CR", "Costa Rica", "Costa Rica", 9.75, -83.75, "R", "América"),
    ("CW", "Curacao", "Curazao", 12.17, -68.99, "R", "América"),
    ("DO", "Dominican Republic", "República Dominicana", 18.74, -70.16, "R", "América"),
    ("EC", "Ecuador", "Ecuador", -1.83, -78.18, "R", "América"),
    ("FK", "Falkland Islands", "Islas Malvinas", -51.70, -57.85, "L", "América"),
    ("GL", "Greenland", "Groenlandia", 64.18, -51.69, "R", "América"),
    ("GT", "Guatemala", "Guatemala", 15.78, -90.23, "R", "América"),
    ("MQ", "Martinique", "Martinica", 14.64, -61.02, "R", "América"),
    ("MX", "Mexico", "México", 23.60, -102.50, "R", "América"),
    ("PA", "Panama", "Panamá", 8.54, -80.78, "R", "América"),
    ("PY", "Paraguay", "Paraguay", -23.44, -58.44, "R", "América"),
    ("PE", "Peru", "Perú", -9.19, -75.00, "R", "América"),
    ("PR", "Puerto Rico", "Puerto Rico", 18.22, -66.59, "R", "América"),
    ("GS", "South Georgia", "Georgia del Sur", -54.28, -36.50, None, "América", "limitada"),
    ("US", "United States", "Estados Unidos", 39.80, -98.60, "R", "América"),
    ("VI", "US Virgin Islands", "Islas Vírgenes de EE. UU.", 18.34, -64.90, "L", "América"),
    ("UY", "Uruguay", "Uruguay", -32.52, -55.77, "R", "América"),
    # ---------------- Oceanía ----------------
    ("AS", "American Samoa", "Samoa Americana", -14.27, -170.70, "R", "Oceanía"),
    ("AU", "Australia", "Australia", -25.27, 133.78, "L", "Oceanía"),
    ("CC", "Cocos Islands", "Islas Cocos", -12.16, 96.87, "L", "Oceanía", "limitada"),
    ("GU", "Guam", "Guam", 13.44, 144.79, "R", "Oceanía"),
    ("NZ", "New Zealand", "Nueva Zelanda", -40.90, 174.89, "L", "Oceanía"),
    ("MP", "Northern Mariana Islands", "Islas Marianas del Norte", 15.18, 145.75, "R", "Oceanía"),
    ("PN", "Pitcairn Islands", "Islas Pitcairn", -25.07, -130.10, "L", "Oceanía", "limitada"),
    ("VU", "Vanuatu", "Vanuatu", -17.73, 168.32, "R", "Oceanía"),
    # ---------------- Antártida ----------------
    ("AQ", "Antarctica", "Antártida", -77.85, 166.67, None, "Antártida", "limitada"),
]

ALL_COUNTRIES = [Country(*r) for r in _RAW]


# Qué tan seguido aparece cada país en el mapa "World" (peso relativo aproximado,
# según cuánta cobertura tiene). Sin esto, el modelo cree que la Antártida es tan
# probable como Canadá y cualquier foto con nieve termina en la Antártida.
PRIORS = {
    "US": 12, "RU": 9, "BR": 8, "CA": 6, "AU": 5, "MX": 4, "JP": 4, "AR": 3.5,
    "IN": 3, "ID": 3, "FR": 3, "ZA": 2.5, "TR": 2.5, "ES": 2, "DE": 2, "IT": 2,
    "GB": 2, "CL": 2, "TH": 2, "CO": 1.5, "PE": 1.5, "PH": 1.5, "KZ": 1.5, "NO": 1.5,
    "SE": 1.5, "FI": 1.5, "PL": 1.5, "NZ": 1.5, "UA": 1, "RO": 1, "KE": 1, "MN": 1,
    "KR": 1, "VN": 1, "BO": 1, "MY": 1, "NG": 0.8, "TW": 0.8, "EC": 0.8, "BW": 0.8,
    "NA": 0.8, "IS": 0.6, "UY": 0.6, "PY": 0.6, "GH": 0.6,
    # territorios y microestados
    "AD": 0.15, "MC": 0.05, "SM": 0.05, "VA": 0.01, "GI": 0.05, "LI": 0.1, "JE": 0.1,
    "IM": 0.15, "AX": 0.2, "FO": 0.3, "SJ": 0.1, "MT": 0.3, "LU": 0.3, "CX": 0.05,
    "CC": 0.02, "PN": 0.01, "GS": 0.01, "AQ": 0.02, "BM": 0.1, "VI": 0.1, "CW": 0.2,
    "MQ": 0.2, "RE": 0.3, "ST": 0.2, "AS": 0.1, "GU": 0.2, "MP": 0.1, "MO": 0.1,
    "HK": 0.3, "SG": 0.3, "FK": 0.1, "GL": 0.3, "QA": 0.3,
}
PRIOR_ALPHA = float(os.environ.get("GEOAI_PRIOR_ALPHA", "0.7"))  # 0 = sin prior, 1 = prior completo


def prior(iso2: str) -> float:
    if iso2 in PRIORS:
        return PRIORS[iso2]
    c = BY_ISO.get(iso2)
    return 0.03 if c and c.coverage == "limitada" else 0.6


def get_countries(include_limited: bool | None = None) -> list[Country]:
    if include_limited is None:
        include_limited = os.environ.get("GEOAI_INCLUDE_LIMITED", "1") != "0"
    return [c for c in ALL_COUNTRIES if include_limited or c.coverage == "oficial"]


BY_ISO = {c.iso2: c for c in ALL_COUNTRIES}
BY_NAME = {c.name.lower(): c for c in ALL_COUNTRIES}
BY_NAME.update({c.nombre.lower(): c for c in ALL_COUNTRIES})

# Alias frecuentes en datasets (OSV-5M usa ISO2; otros usan nombres)
ALIASES = {
    "czech republic": "CZ", "turkiye": "TR", "türkiye": "TR", "uk": "GB",
    "great britain": "GB", "england": "GB", "scotland": "GB", "wales": "GB",
    "usa": "US", "united states of america": "US", "korea": "KR",
    "republic of korea": "KR", "russian federation": "RU", "macao": "MO",
    "swaziland": "SZ", "macedonia": "MK", "curaçao": "CW", "réunion": "RE",
    "são tomé and príncipe": "ST", "viet nam": "VN", "lao pdr": "LA",
    "åland": "AX", "aland": "AX", "falklands": "FK",
}


def lookup(value: str) -> Country | None:
    """Encuentra un país por ISO2, nombre en inglés, español o alias."""
    if not value:
        return None
    v = value.strip()
    if v.upper() in BY_ISO:
        return BY_ISO[v.upper()]
    low = v.lower()
    if low in BY_NAME:
        return BY_NAME[low]
    if low in ALIASES:
        return BY_ISO[ALIASES[low]]
    return None
