using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

public class size : MonoBehaviour
{
    public static int t_input;
    InputField textInput;

    // Start is called before the first frame update
    void Start()
    {
        t_input = 6;
        textInput = GameObject.Find("InputField").GetComponent<InputField>();
    }

    public void SizeChange(string text)
    {
        t_input = int.Parse(textInput.text);
    }

}
