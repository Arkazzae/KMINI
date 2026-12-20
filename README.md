<p align="center">
  <img src="docs/assets/banner.png" width="100%" alt="KMINI. A render of a small radio module with the K mark engraved on its shield.">
</p>

# KMINI

KMINI is a family of very small action selection models that run offline on microcontrollers.

You pass the model a short request and a list of options. It returns a probability for each option, then picks one, asks for clarification, or does nothing. The options can change on every call without retraining. The model selects text. It does not generate text and does not operate hardware.

## Status

**Early work. There are no weights and no results yet.**

This repository will hold the English model. It is trained from scratch and sized so that the weights and firmware fit boards with 4 MB of flash, such as the ESP8266 and the common ESP32 modules. Data collection and the evaluation design come first.

## License

The code in this repository is released under the [MIT License](LICENSE). Weights and datasets will state their own terms when they are published, because they also depend on the licences of the training data.
