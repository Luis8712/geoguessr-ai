"""
Base de pistas ("metas") por país. Se inyectan en el prompt del razonador
solo para los países candidatos, para que compare pistas concretas.

Están solo las pistas más estables (idioma/escritura, conducción, dominio,
señales y matrículas muy conocidas). Las metas finas (bolardos exactos,
postes, generación de cámara, auto de Google) cambian con cada actualización
de cobertura: agrégalas tú desde plonkit.net en `clues_extra.json`
(mismo formato: {"ISO2": ["pista", ...]}), que se mezcla automáticamente.
"""

import json
import os

from .countries import BY_ISO

GENERAL_GUIDE = """Guía general de deducción (de más a menos fiable):
1. Texto: idioma, escritura y diacríticos de carteles; dominios (.cl, .com.br), prefijos telefónicos.
2. Lado de conducción (autos estacionados, sentido del tráfico, posición de las señales).
3. Líneas de la calzada: color de la línea central (amarilla en casi toda América), bordes, discontinuas.
4. Señalética: forma/color de las señales de advertencia (rombo amarillo en América/Oceanía/partes de Asia;
   triángulo con borde rojo en Europa/África/Asia occidental), señales de pare, nombres de calles.
5. Mobiliario vial: bolardos, postes (madera/hormigón/metal), guardarraíles, chevrones.
6. Matrículas: franja azul UE, amarillas (Países Bajos, Luxemburgo, Israel, trasera en Reino Unido).
7. Auto de Google y cámara (generación, antena, barra, auto visible en el reflejo o la sombra).
8. Paisaje: vegetación, color del suelo, relieve, clima, nieve, altura del sol (sol al norte = hemisferio sur).
9. Arquitectura, techos, vehículos típicos (tuk-tuks, motos), ropa de las personas.
Combina varias pistas; una sola pista débil no basta para descartar."""

CLUES: dict[str, list[str]] = {
    # Europa
    "AL": ["Albanés: letras ë y ç ('rruga' = calle)", "Bunkers de hormigón en el campo"],
    "AD": ["Catalán en carteles", "Pirineos, valles estrechos y muy montañoso"],
    "AT": ["Alemán", "Postes delimitadores con reflector en el borde de la carretera, terreno alpino"],
    "AX": ["Sueco (aunque pertenece a Finlandia)", "Islas bajas con granito y pinos"],
    "BY": ["Cirílico bielorruso: letra ў e і", "Cobertura muy escasa"],
    "BE": ["Neerlandés (norte) o francés (sur), a veces ambos", "Matrículas blancas con letras rojas"],
    "BA": ["Latino y cirílico mezclados", "Cobertura limitada"],
    "BG": ["Cirílico búlgaro: 'ъ' muy frecuente, sin ы ni э"],
    "HR": ["Croata: č, ć, š, ž, đ", "Costa adriática caliza o llanura panónica"],
    "CY": ["Griego y turco; conduce por la IZQUIERDA", "Matrículas amarillas traseras"],
    "CZ": ["Checo: ř, ě, ů"],
    "DK": ["Danés: æ, ø, å", "Muy plano"],
    "EE": ["Estonio: õ, ä, ö, ü; vocales dobles"],
    "FO": ["Feroés: ð, ø", "Islas sin árboles, acantilados, pasto verde"],
    "FI": ["Finés (vocales dobles, ä, ö) y a veces sueco", "Bosques de pino y abedul, rocas de granito"],
    "FR": ["Francés", "Líneas laterales discontinuas largas", "Matrículas con franja azul en ambos lados"],
    "GE": ["Escritura georgiana (Mkhedruli), redondeada y única", "Montañas del Cáucaso"],
    "DE": ["Alemán ('straße')", "Postes delimitadores blancos con franja negra"],
    "GI": ["Inglés; conduce por la derecha", "El Peñón visible"],
    "GR": ["Alfabeto griego", "Pequeños santuarios al borde del camino, olivos, paisaje seco"],
    "HU": ["Húngaro: ő, ű, 'utca'"],
    "IS": ["Islandés: þ, ð, æ", "Paisaje volcánico sin árboles"],
    "IE": ["Inglés e irlandés (gaélico) en señales; conduce por la IZQUIERDA",
           "Señales de advertencia en rombo amarillo (como en América)", "Líneas laterales amarillas"],
    "IM": ["Inglés; conduce por la izquierda", "Isla pequeña, muros de piedra"],
    "IT": ["Italiano ('via')", "Líneas blancas; arquitectura de piedra y tejas"],
    "JE": ["Inglés y nombres franceses; conduce por la izquierda"],
    "LV": ["Letón: ā, ē, ī, ū, ģ, ķ, ļ, ņ"],
    "LI": ["Alemán", "Valle del Rin alpino, muy pequeño"],
    "LT": ["Lituano: ė, ų, į, ū, č, š, ž"],
    "LU": ["Francés/alemán/luxemburgués", "Matrículas amarillas"],
    "MT": ["Maltés: ħ, ġ, ż; conduce por la IZQUIERDA", "Piedra caliza amarilla, muy seco"],
    "MC": ["Francés", "Ciudad densa sobre la costa"],
    "ME": ["Latino y cirílico", "Montañas kársticas junto al Adriático"],
    "NL": ["Neerlandés ('straat', 'weg')", "Matrículas amarillas delante y detrás",
           "Ciclovías de ladrillo rojo, muy plano"],
    "MK": ["Cirílico macedonio: ѓ, ќ, ѕ, љ, њ, џ"],
    "NO": ["Noruego: æ, ø, å", "Línea central amarilla", "Fiordos y montañas"],
    "PL": ["Polaco: ł, ś, ź, ż, ą, ę"],
    "PT": ["Portugués: ã, õ, ç", "Calzada de adoquines; techos de teja"],
    "RO": ["Rumano: ă, â, î, ș, ț"],
    "RU": ["Cirílico ruso: ы, э, ъ (no tiene і ni ї)", "Bosques de abedul, distancias enormes"],
    "SM": ["Italiano", "Ciudad en lo alto de un monte"],
    "RS": ["Cirílico serbio (ђ, ћ, џ, љ, њ) y también latino"],
    "SK": ["Eslovaco: ä, ľ, ĺ, ŕ, ô"],
    "SI": ["Esloveno: č, š, ž (sin ć ni đ)"],
    "ES": ["Español (ñ); catalán, gallego o vasco según la región"],
    "SJ": ["Noruego; ártico sin árboles", "Cobertura casi solo en Longyearbyen"],
    "SE": ["Sueco: å, ä, ö", "Bosques de coníferas, casas rojas de madera"],
    "CH": ["Alemán, francés o italiano según cantón", "Paisaje alpino muy cuidado"],
    "TR": ["Turco: ı (i sin punto), ğ, ş, ç", "Mezquitas con minaretes"],
    "UA": ["Cirílico ucraniano: і, ї, є, ґ (no tiene ы ni э)"],
    "GB": ["Inglés; conduce por la IZQUIERDA", "Matrícula delantera blanca y trasera amarilla",
           "Galés (ll, dd, w como vocal) en Gales"],
    "VA": ["Italiano/latín; cobertura muy limitada"],
    # Asia
    "BD": ["Escritura bengalí; conduce por la izquierda", "Muy denso, ciclorrickshaws"],
    "BT": ["Escritura tibetana (dzongkha) e inglés; conduce por la izquierda", "Himalaya"],
    "KH": ["Escritura jemer (con muchos ganchos y curvas)", "Suelo rojo, casas sobre pilotes"],
    "CN": ["Caracteres chinos simplificados", "Cobertura muy limitada"],
    "CX": ["Inglés; conduce por la izquierda", "Isla tropical con selva"],
    "HK": ["Chino tradicional e inglés; conduce por la izquierda", "Rascacielos densos"],
    "IN": ["Devanagari u otras escrituras índicas; conduce por la izquierda",
           "Auto-rickshaws, vacas en la calle"],
    "ID": ["Indonesio ('jalan' = calle); conduce por la IZQUIERDA", "Vegetación tropical, motos"],
    "IQ": ["Árabe y kurdo; cobertura limitada"],
    "IL": ["Hebreo (y árabe/inglés)", "Matrículas amarillas"],
    "JP": ["Kana y kanji; conduce por la IZQUIERDA",
           "Postes con franjas amarillas y negras, espejos convexos en cruces"],
    "JO": ["Árabe", "Desierto, edificios de piedra clara"],
    "KZ": ["Cirílico kazajo: ә, ғ, қ, ң, ө, ұ, ү, һ, і", "Estepa plana"],
    "KG": ["Cirílico kirguís: ң, ө, ү", "Montañas altas"],
    "LA": ["Escritura lao (más redondeada que la tailandesa)", "Conduce por la DERECHA (Tailandia por la izquierda)"],
    "LB": ["Árabe y francés"],
    "MO": ["Chino tradicional y portugués; conduce por la izquierda"],
    "MY": ["Malayo ('jalan'); conduce por la izquierda", "Palma aceitera"],
    "MN": ["Cirílico mongol: ө, ү", "Estepa sin árboles"],
    "NP": ["Devanagari; conduce por la izquierda", "Himalaya, terrazas"],
    "OM": ["Árabe", "Montañas rocosas y desierto"],
    "PK": ["Urdu (escritura árabe); conduce por la izquierda"],
    "PS": ["Árabe; cobertura limitada"],
    "PH": ["Inglés y filipino; conduce por la DERECHA", "Jeepneys y tricycles"],
    "QA": ["Árabe e inglés", "Desierto plano, autopistas modernas"],
    "SG": ["Inglés, chino, malayo, tamil; conduce por la izquierda", "Ciudad-estado muy limpia"],
    "KR": ["Hangul (letras con círculos y bloques)", "Apartamentos altos en serie"],
    "LK": ["Escritura cingalesa (muy redondeada) y tamil; conduce por la izquierda"],
    "TW": ["Chino tradicional", "Muchas motos, edificios con fachadas de azulejo"],
    "TH": ["Escritura tailandesa; conduce por la IZQUIERDA",
           "Señales de advertencia en rombo amarillo"],
    "AE": ["Árabe e inglés", "Desierto, infraestructura moderna"],
    "VN": ["Vietnamita: alfabeto latino con muchísimos diacríticos (ơ, ư, đ)", "Muchas motos"],
    # África
    "BW": ["Inglés y setswana; conduce por la izquierda", "Sabana seca y plana"],
    "EG": ["Árabe; cobertura limitada"],
    "SZ": ["Inglés y siswati; conduce por la izquierda", "Colinas verdes"],
    "GH": ["Inglés; conduce por la DERECHA", "Suelo rojo, vegetación tropical"],
    "KE": ["Inglés y suajili; conduce por la izquierda", "Auto de Google con snorkel en gran parte de la cobertura"],
    "LS": ["Inglés y sesoto; conduce por la izquierda", "Montañas altas sin árboles"],
    "MG": ["Malgache y francés; cobertura limitada"],
    "ML": ["Francés; cobertura limitada"],
    "NA": ["Inglés, afrikáans, alemán; conduce por la izquierda", "Desierto muy seco"],
    "NG": ["Inglés; conduce por la DERECHA", "Muy denso en ciudades"],
    "RE": ["Francés (Francia de ultramar)", "Isla volcánica tropical, señales francesas"],
    "RW": ["Kinyarwanda, inglés, francés; conduce por la DERECHA", "Colinas verdes muy pobladas"],
    "ST": ["Portugués", "Isla tropical pequeña"],
    "SN": ["Francés; conduce por la derecha", "Sahel arenoso, baobabs"],
    "ZA": ["Inglés y afrikáans; conduce por la izquierda", "Líneas laterales amarillas"],
    "TZ": ["Suajili e inglés; conduce por la izquierda"],
    "TN": ["Árabe y francés", "Olivos, paisaje seco"],
    "UG": ["Inglés; conduce por la izquierda", "Suelo rojo, vegetación verde"],
    # América
    "AR": ["Español rioplatense", "Matrículas blancas con franja azul (Mercosur) o negras antiguas"],
    "BM": ["Inglés; conduce por la izquierda", "Casas pastel con techos blancos escalonados"],
    "BO": ["Español", "Altiplano muy alto y seco, o llanos tropicales"],
    "BR": ["Portugués (ã, ç, 'rua', 'avenida')", "Línea central amarilla", "Suelo rojo en el interior"],
    "CA": ["Inglés o francés (Quebec)", "Línea central amarilla", "Rombos amarillos de advertencia"],
    "CL": ["Español", "Cordillera de los Andes al este si se ve; Atacama en el norte",
           "Matrículas blancas"],
    "CO": ["Español", "Matrículas amarillas", "Línea central amarilla, terreno montañoso"],
    "CR": ["Español", "Vegetación tropical, techos de zinc"],
    "CW": ["Papiamento y neerlandés", "Isla seca con cactus"],
    "DO": ["Español", "Caribe tropical, motoconchos"],
    "EC": ["Español", "Andes o costa tropical"],
    "FK": ["Inglés; conduce por la izquierda", "Sin árboles, viento, casas con techos de colores"],
    "GL": ["Groenlandés y danés", "Casas de colores sobre roca, sin árboles"],
    "GT": ["Español", "Volcanes, vegetación tropical"],
    "MQ": ["Francés (Francia de ultramar)", "Isla tropical caribeña con señales francesas"],
    "MX": ["Español", "Topes (reductores) y señales 'ALTO'", "Línea central amarilla"],
    "PA": ["Español", "Tropical"],
    "PY": ["Español y guaraní", "Suelo rojo, llano"],
    "PE": ["Español", "Costa desértica, Andes o selva"],
    "PR": ["Español; señales de estilo EE. UU. ('PARE')", "Caribe tropical"],
    "GS": ["Inglés; prácticamente sin carreteras"],
    "US": ["Inglés", "Línea central amarilla", "Rombos amarillos de advertencia; señales verdes de autopista"],
    "VI": ["Inglés; conduce por la IZQUIERDA con autos de volante a la izquierda"],
    "UY": ["Español", "Praderas onduladas, muy llano"],
    # Oceanía
    "AS": ["Inglés y samoano", "Isla tropical volcánica"],
    "AU": ["Inglés; conduce por la izquierda", "Rombos amarillos de advertencia, eucaliptos, suelo rojo en el interior"],
    "CC": ["Inglés; atolón; cobertura limitada"],
    "GU": ["Inglés; estilo EE. UU.", "Isla tropical"],
    "NZ": ["Inglés y maorí; conduce por la izquierda", "Colinas verdes, helechos"],
    "MP": ["Inglés; estilo EE. UU.", "Isla tropical"],
    "PN": ["Inglés; cobertura mínima"],
    "VU": ["Bislama, inglés, francés; conduce por la derecha", "Isla tropical"],
    "AQ": ["Hielo y bases científicas; cobertura mínima"],
}


def _load_extra() -> dict[str, list[str]]:
    path = os.path.join(os.path.dirname(__file__), "..", "clues_extra.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


_EXTRA = _load_extra()


def clues_for(iso2: str) -> list[str]:
    c = BY_ISO.get(iso2)
    out = list(CLUES.get(iso2, [])) + list(_EXTRA.get(iso2, []))
    if c and c.drive:
        out.append("Conduce por la " + ("izquierda" if c.drive == "L" else "derecha"))
    tld = ".uk" if iso2 == "GB" else "." + iso2.lower()
    out.append(f"Dominio web {tld}")
    return out


def clues_block(iso_list: list[str]) -> str:
    lines = []
    for iso in iso_list:
        c = BY_ISO.get(iso)
        if not c:
            continue
        lines.append(f"- {c.nombre} ({c.name}): " + "; ".join(clues_for(iso)))
    return "\n".join(lines)
