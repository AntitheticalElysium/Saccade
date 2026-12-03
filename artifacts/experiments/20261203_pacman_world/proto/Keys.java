// Key presses on the X display: java Keys.java KEY[+MOD] ... (e.g. RIGHT ENTER A+ALT SLEEP2000)
import java.awt.Robot;
import java.awt.event.KeyEvent;
public class Keys {
    public static void main(String[] a) throws Exception {
        Robot r = new Robot();
        for (String k : a) {
            if (k.startsWith("SLEEP")) { Thread.sleep(Long.parseLong(k.substring(5))); continue; }
            String[] p = k.split("\\+");
            int code = KeyEvent.class.getField("VK_" + p[0]).getInt(null);
            int mod = p.length > 1 ? KeyEvent.class.getField("VK_" + p[1]).getInt(null) : 0;
            if (mod != 0) r.keyPress(mod);
            r.keyPress(code); Thread.sleep(60); r.keyRelease(code);
            if (mod != 0) r.keyRelease(mod);
            Thread.sleep(400);
        }
    }
}
