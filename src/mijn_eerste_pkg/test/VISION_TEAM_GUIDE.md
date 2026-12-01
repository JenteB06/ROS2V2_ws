# Vision-check integratie voor de RTSL Doosan-executor

## Doel

Dit document beschrijft hoe het vision-team een cameracontrole aansluit op de
RTSL-executor. De gewenste programmastroom is:

1. De executor leest een `check`-opdracht uit `Human.json`.
2. De vision-node krijgt het gevraagde beeldgebied en controleert een verse
   cameraframe met het ML-model.
3. Als in dat gebied een buis wordt gevonden, geeft de check `true` terug en
   voert de executor de volgende RTSL-opdracht uit.
4. Als er geen buis wordt gevonden, stopt de executor met `E_CHECK_FAILED`.
5. Als camera, service of model niet werkt, stopt de executor met een
   apparaatfout. Een technische storing mag nooit als `true` worden behandeld.

De check staat vooraan in het voorbeeldprogramma. Daarmee kan een mislukte of
niet-beschikbare vision-check geen latere robot- of gripperopdracht doorlaten.

## Bestanden en integratiepunten

- `Human.json`: bevat de RTSL-opdracht en het te controleren beeldgebied.
- `rtsl_doosan_executor_3.py`: parseert de opdracht en roept de vision-hook aan.
- `vision_check_tube_in_region(node, region, line)`: de functie die het
  vision-team moet invullen. Zoek op die functienaam in de executor.

De executor kent de camera, het model, het ROS-topic en het vision-service
type nog niet. De hook is daarom bewust een stub die stopt met `E_UNSUPPORTED`.
Verwijder die fail-closed stub pas wanneer de echte koppeling en tests werken.

## JSON-interface

De huidige voorbeeldopdracht in `Human.json` is:

```json
{
  "task": "check",
  "condition": "tube_in_region",
  "region": {"x": 100, "y": 100, "width": 300, "height": 200},
  "comment": "Vision team: replace this example ROI with the tube search area in camera pixels."
}
```

Velden:

| Veld | Betekenis | Validatie in de executor |
|---|---|---|
| `task` | Moet `check` zijn. | Verplicht. |
| `condition` | Voor deze implementatie `tube_in_region`. | Andere waarden worden afgewezen. |
| `region.x` | Linker pixelcoördinaat van de ROI. | Geheel getal, minimaal 0. |
| `region.y` | Bovenste pixelcoördinaat van de ROI. | Geheel getal, minimaal 0. |
| `region.width` | Breedte van de ROI in pixels. | Geheel getal groter dan 0. |
| `region.height` | Hoogte van de ROI in pixels. | Geheel getal groter dan 0. |
| `comment` | Vrije uitleg voor mensen; heeft geen invloed op detectie. | Optioneel tekstveld. |

### Coördinatenafspraak

De ROI is een rechthoek in **pixelcoördinaten van de cameraframe**:

- oorsprong `(0, 0)` linksboven;
- `x` neemt toe naar rechts;
- `y` neemt toe naar beneden;
- `width` en `height` zijn afmetingen, geen eindcoördinaten;
- de rechthoek loopt van `(x, y)` tot `(x + width, y + height)`.

De executor valideert niet of de ROI binnen het camerabeeld valt, omdat hij de
beeldafmetingen niet kent. De vision-node moet de ROI bij elke aanvraag
controleren tegen de afmetingen van de gebruikte frame. Een ROI buiten het
beeld is een configuratiefout en mag niet als “geen buis” of “buis gevonden”
worden geïnterpreteerd.

Gebruik één vaste coördinatenruimte. Als het model een verkleinde of bijgesneden
afbeelding gebruikt, converteer de ROI expliciet tussen de oorspronkelijke
cameraframe en de modelafbeelding. Leg vast welke frame de ROI beschrijft.

## ROS-interface die nodig is

Spreek met het robotteam af welke bestaande vision-node en ROS-interface worden
gebruikt. Een request/response-service past goed bij deze synchronische RTSL
check. De service moet minimaal deze gegevens kunnen uitwisselen:

### Request

- `x`, `y`, `width`, `height` als gehele pixelwaarden;
- optioneel een `request_id` of timestamp als de vision-node aanvragen moet
  correleren.

### Response

- `detected`: boolean;
- `class_name`: herkende klasse, bijvoorbeeld `tube`;
- `confidence`: modelconfidence als getal tussen 0 en 1;
- `message`: korte uitlegregel voor logging;
- bij voorkeur frame timestamp of image sequence number, zodat een verse
  waarneming controleerbaar is.

Dit is een interfacecontract, geen bestaande ROS-service in deze workspace.
Als er al een service of action bestaat, map die dan in de hook naar dit
contract. Anders moet het vision-team de service/interface-package toevoegen
en bouwen. Gebruik geen `std_srvs/Trigger` als daarmee de ROI niet kan worden
meegestuurd.

## Detectiegedrag vastleggen

De term “buis in gebied” moet één testbare betekenis krijgen. Leg met het
robotteam minimaal het volgende vast voordat de implementatie klaar is:

1. Welke modelklasse geldt als buis, bijvoorbeeld exact `tube`.
2. Welke minimumconfidence vereist is. Zet die als benoemde configuratiewaarde
   in de vision-node; kies geen verborgen drempel in de executor.
3. Wanneer een detectie in de ROI ligt. Een bruikbare beginregel is dat het
   midden van de bounding box binnen de ROI valt. Als gedeeltelijke overlap
   voldoende is, definieer dan een minimale overlapfractie.
4. Of één detectie genoeg is of dat meerdere opeenvolgende frames vereist
   zijn. Als meerdere frames nodig zijn, voer die controle in de vision-node
   uit en geef pas daarna één definitief antwoord terug.
5. Hoe omgegaan wordt met meerdere buizen, lege frames, ongeldige beelden en
   een model dat geen resultaat teruggeeft.

Een modelresultaat `detected=true` moet betekenen dat aan klasse-,
confidence- en ROI-regels is voldaan. Anders geeft de service `detected=false`
terug. Camera- of modelstoringen zijn geen geldige negatieve detectie: die
moeten als servicefout of timeout zichtbaar blijven.

## De executor-hook implementeren

Implementeer de functie `vision_check_tube_in_region(node, region, line)` in
`rtsl_doosan_executor_3.py`. De functie krijgt:

- `node`: de bestaande `rclpy`-node van de executor;
- `region`: dictionary met gehele waarden `x`, `y`, `width`, `height`;
- `line`: RTSL-regelnummer voor foutmeldingen.

De functie moet exact `True` of `False` teruggeven. De executor controleert het
type strikt; retourneer dus niet een response-object, string of confidence-getal
als vervanging voor de boolean.

Aanbevolen stappen in de hook:

1. Maak of gebruik een client voor de afgesproken vision-service.
2. Wacht maximaal een begrensde tijd op de service. Blijf niet oneindig wachten.
3. Vul de vier ROI-velden in de request.
4. Vraag een **verse** inference aan. Gebruik geen oude detectie die vóór deze
   RTSL-regel is gemaakt.
5. Wacht begrensd op de response. Bij timeout: cancel de future indien
   mogelijk en gooi `RuntimeError` met een begrijpelijke melding.
6. Controleer response-velden, frameversheid en confidence-regel.
7. Log desgewenst confidence, klasse, timestamp en message met `note(...)`.
8. Geef `True` terug als de buis volgens de vastgelegde regels in de ROI ligt;
   anders `False`.

Als de gekozen ROS-service-client asynchroon wordt aangeroepen, gebruik dan
dezelfde timeoutdiscipline als de bestaande `call_service(...)`-helper. Houd
rekening met het feit dat de executor momenteel synchroon per RTSL-regel werkt.
Maak een client bij voorkeur één keer in `main()` en geef die door aan de
uitvoerlaag wanneer de interface is gekozen; maak niet onnodig voor iedere
check een nieuwe client.

### Foutafhandeling in de executor

- `True`: de executor emit een `ok`-regel en gaat door.
- `False`: de executor emit `E_CHECK_FAILED` en stopt direct.
- hook nog niet aangesloten: `E_UNSUPPORTED` en stoppen.
- service/camera/model niet beschikbaar of timeout: `E_DEVICE` en stoppen.
- ongeldige ROI in JSON: `E_PARSE` tijdens het parsen, vóór uitvoering.
- hook retourneert iets anders dan een boolean: `E_DEVICE` en stoppen.

Laat servicefouten niet vallen in een `except`-blok dat `True` retourneert.
Verander `execute_plan` niet zo dat errors worden genegeerd; het stoppen bij een
mislukte check is de veiligheidsbarrière voor de volgende robotopdrachten.

## Testplan

Test de vision-node eerst los van de robot. Gebruik vaste testbeelden of
synthetische modelresponses zodat de uitkomsten reproduceerbaar zijn.

### Vision-unit-tests

- buis met voldoende confidence, midden van bounding box binnen ROI → `true`;
- geen buis in frame → `false`;
- buis buiten ROI → `false`;
- confidence onder ingestelde drempel → `false`;
- ROI begint op `(0, 0)` → correct verwerken;
- ROI precies tegen de rechter- of onderrand van het beeld → correct
  verwerken;
- ROI buiten beeld, nulbreedte, negatieve waarde of ongeldige frame →
  configuratiefout/servicefout, nooit `true`;
- oude timestamp of hergebruikte response → afwijzen of opnieuw aanvragen;
- vision-node offline en service-timeout → fout, nooit `true`.

### Executor-integratietests

Voer eerst uit met robotbeweging uitgeschakeld (`RTSL_DRY_RUN=1`) en met een
test-vision-node. De vision-check blijft in dry-run actief; alleen robot- en
gripperuitgangen worden onderdrukt.

1. **Positief geval:** stub/service antwoordt `true`. Verwacht `status: ok` op
   de checkregel en daarna uitvoering van de volgende RTSL-regel.
2. **Negatief geval:** antwoord `false`. Verwacht `E_CHECK_FAILED`; geen latere
   RTSL-regel mag uitgevoerd worden.
3. **Service ontbreekt:** verwacht `E_DEVICE` of de overeengekomen duidelijke
   fout; geen latere RTSL-regel mag worden uitgevoerd.
4. **Timeout/ongeldig antwoord:** verwacht een fout; nooit doorgaan.
5. **Ongeldige JSON-ROI:** verwacht `E_PARSE` vóór ROS-bewegingen.

Controleer de uitvoerregel van een geslaagde check. Die bevat de condition, de
ROI en `detected: true`. Bij een negatieve check bevat de fout het regelnummer
en de melding dat geen buis in het geconfigureerde gebied is gedetecteerd.

Test de volgende robotbewegingen pas nadat deze tests in simulatie slagen.
Laat bij een check-fout expliciet zien dat er geen `move_joint`, `move_line` of
gripperuitgang ná de check is uitgevoerd.

## Wat de huidige voorbeeld-JSON doet

De check staat als eerste instructie in `Human.json`. De voorbeeld-ROI is
`x=100`, `y=100`, `width=300`, `height=200`; pas die waarden aan de echte
camerabeeldresolutie en de gewenste buiszone aan. De daaropvolgende bestaande
robot- en gripperopdrachten worden alleen bereikt als de check `True` oplevert.

Zolang de stub nog actief is, stopt de executor op regel 1 met `E_UNSUPPORTED`.
Dat is verwacht gedrag en voorkomt dat het programma doet alsof vision al
werkt.
