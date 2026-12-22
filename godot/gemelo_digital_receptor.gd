extends Node3D
## Receptor abierto del Gemelo Digital (Godot 4.x + AGsGPT FastAPI + LQR/MuJoCo).
## Licencia: MIT

@export var api_host: String = "127.0.0.1"
@export var api_port: int = 8000
@export var api_path: String = "/v1/digital-twin/step"
@export var s21_transmision: float = 0.88
@export var e_loc_v_m: float = 12.5
@export var estable_circadiano: bool = true
@export var target_pos: float = 0.0
@export var intervalo_consulta_s: float = 0.05

var _http: HTTPRequest
var _tiempo_acumulado: float = 0.0
var _peticion_en_curso: bool = false

@onready var _cuerpo_resonante: Node3D = $CuerpoResonante
@onready var _hud_label: Label3D = $HudTelemetria


func _ready() -> void:
	_http = HTTPRequest.new()
	add_child(_http)
	_http.request_completed.connect(_on_request_completed)


func _process(delta: float) -> void:
	_tiempo_acumulado += delta
	if _tiempo_acumulado >= intervalo_consulta_s and not _peticion_en_curso:
		_tiempo_acumulado = 0.0
		_solicitar_paso_gemelo()


func _solicitar_paso_gemelo() -> void:
	_peticion_en_curso = true
	var payload := {
		"s21": s21_transmision,
		"e_loc": e_loc_v_m,
		"estable_circ": estable_circadiano,
		"target_pos": target_pos
	}
	var headers := PackedStringArray(["Content-Type: application/json"])
	var endpoint := "%s://%s:%d%s" % ["http", api_host, api_port, api_path]
	var err := _http.request(endpoint, headers, HTTPClient.METHOD_POST, JSON.stringify(payload))
	if err != OK:
		_peticion_en_curso = false


func _on_request_completed(result: int, response_code: int, _headers: PackedStringArray, body: PackedByteArray) -> void:
	_peticion_en_curso = false
	if result != HTTPRequest.RESULT_SUCCESS or response_code != 200:
		return

	var json_text := body.get_string_from_utf8()
	var parsed: Variant = JSON.parse_string(json_text)
	if typeof(parsed) != TYPE_DICTIONARY:
		return

	var data: Dictionary = parsed
	if data.get("status", "") != "ok":
		return

	var dyn: Dictionary = data.get("estado_dinamico", {})
	var bayes: Dictionary = data.get("inferencia_bayesiana", {})
	var pos_z: float = float(dyn.get("posicion_m", 0.0))
	var u_ctrl: float = float(dyn.get("u_control_lqr", 0.0))
	var scale_t: float = clampf(float(data.get("godot_time_scale", 1.0)), 0.05, 2.0)

	# Escala de tiempo de escena logaritmica (reemplaza CustomTimeDilation de UE5/UE6)
	Engine.time_scale = scale_t

	if _cuerpo_resonante:
		_cuerpo_resonante.position.y = 0.5 + pos_z

	if _hud_label:
		_hud_label.text = "Step %d | z=%.4f m | u_LQR=%.3f | t_scale=%.3f\nP(nominal)=%.3f" % [
			int(data.get("step", 0)),
			pos_z,
			u_ctrl,
			scale_t,
			float(bayes.get("nominal_estable", 0.0))
		]
